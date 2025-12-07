import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import akshare as ak
import re

# --- 1. 页面设置 ---
st.set_page_config(page_title="全球股市共振助手", layout="wide")
st.title("🌏 全球股市趋势共振判定 (A股+美股)")
st.caption("双引擎内核：支持美股代码 (如 NVDA) 及 A股/ETF代码 (如 600519, 510300)")

# --- 2. 侧边栏：用户输入 ---
with st.sidebar:
    st.header("参数设置")
    # 提示用户支持两种格式
    ticker_input = st.text_input("输入代码", value="QQQM").strip().upper()
    
    # 简单的逻辑判断代码类型
    is_cn_stock = bool(re.match(r'^\d+$', ticker_input)) # 全数字默认为A股
    market_label = "🇨🇳 中国A股" if is_cn_stock else "🇺🇸 美股/港股"
    
    st.info(f"识别为: {market_label}")
    
    st.markdown("---")
    st.markdown("**策略说明 (MACD+RSI+KDJ)：**")
    st.markdown("🟢 **买入：** RSI<40 + KDJ金叉 + 趋势向好")
    st.markdown("🔴 **卖出：** RSI>70 + KDJ死叉 + 趋势坏")

# --- 3. 数据获取引擎 (核心修改部分) ---
@st.cache_data(ttl=3600) # 缓存数据1小时，避免频繁请求
def get_stock_data(ticker, is_cn):
    try:
        df = pd.DataFrame()
        
        if is_cn:
            # === A股处理逻辑 (使用 AkShare) ===
            # 1. 尝试作为个股获取 (前复权)
            try:
                df = ak.stock_zh_a_hist(symbol=ticker, period="daily", adjust="qfq")
            except:
                # 2. 如果失败，尝试作为ETF获取
                try:
                    df = ak.fund_etf_hist_em(symbol=ticker, period="daily", adjust="qfq")
                except:
                    return None

            if df.empty: return None
            
            # 清洗数据，统一列名为英文，方便后面计算
            # AkShare返回列名通常是中文：日期, 开盘, 收盘, 最高, 最低...
            rename_map = {
                "日期": "Date", "收盘": "Close", "开盘": "Open", 
                "最高": "High", "最低": "Low", "成交量": "Volume"
            }
            df = df.rename(columns=rename_map)
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            
            # A股只需最近1年数据用于计算即可
            df = df.sort_index().tail(300) 

        else:
            # === 美股处理逻辑 (使用 yfinance) ===
            df = yf.download(ticker, period="1y", progress=False)
            if df.empty: return None
            # yfinance 新版可能返回多层索引，需要扁平化
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
        
        return df

    except Exception as e:
        print(f"Data Fetch Error: {e}")
        return None

# --- 4. 核心计算逻辑 (保持不变) ---
def calculate_indicators(df):
    # 确保是数值类型
    cols = ['Close', 'High', 'Low']
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        
    # 1. MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['DIF'] = exp1 - exp2
    df['DEA'] = df['DIF'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = (df['DIF'] - df['DEA']) * 2

    # 2. RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # 3. KDJ
    low_min = df['Low'].rolling(window=9).min()
    high_max = df['High'].rolling(window=9).max()
    rsv = (df['Close'] - low_min) / (high_max - low_min) * 100
    df['K'] = rsv.ewm(com=2).mean()
    df['D'] = df['K'].ewm(com=2).mean()
    df['J'] = 3 * df['K'] - 2 * df['D']
    
    return df

# --- 5. 信号判断逻辑 (保持不变) ---
def analyze_signal(df):
    curr = df.iloc[-1]
    prev = df.iloc[-2]
    
    signal = "⚪ 观望 (Hold)"
    color = "gray"
    reason = []

    macd_trend = "水上强势" if curr['DIF'] > 0 else "水下弱势"
    
    # KDJ 信号
    kdj_gold = (curr['J'] > curr['D']) and (prev['J'] <= prev['D'])
    kdj_dead = (curr['J'] < curr['D']) and (prev['J'] >= prev['D'])

    # === 买入逻辑 ===
    if curr['RSI'] < 45: # A股有时候跌不到30，放宽到45
        if kdj_gold:
            signal = "🟢 强烈买入 (Strong Buy)"
            color = "green"
            reason.append(f"低位金叉 (RSI:{curr['RSI']:.0f})")
        elif curr['MACD_Hist'] > prev['MACD_Hist'] and curr['MACD_Hist'] < 0:
            signal = "🟢 尝试抄底 (Buy Dip)"
            color = "lightgreen"
            reason.append("动能修复")

    # === 卖出逻辑 ===
    elif curr['RSI'] > 70:
        if kdj_dead:
            signal = "🔴 坚决清仓 (Strong Sell)"
            color = "red"
            reason.append(f"高位死叉 (RSI:{curr['RSI']:.0f})")
        else:
            signal = "🟠 减仓止盈 (Reduce)"
            color = "orange"
            reason.append("超买区域")
            
    # === 顺势回调逻辑 ===
    elif macd_trend == "水上强势" and 45 <= curr['RSI'] <= 60 and kdj_gold:
         signal = "🟢 顺势加仓 (Add)"
         color = "green"
         reason.append("上升中继金叉")

    if not reason: reason.append("无明确信号")
    return signal, color, " + ".join(reason), macd_trend

# --- 6. 主程序运行 ---
if ticker_input:
    df = get_stock_data(ticker_input, is_cn_stock)
    
    if df is not None and len(df) > 30:
        df = calculate_indicators(df)
        latest = df.iloc[-1]
        signal_text, signal_color, signal_reason, macd_status = analyze_signal(df)
        
        st.subheader(f"{ticker_input} ({market_label}) 诊断结果")
        
        # 顶部三大指标
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("最新收盘", f"{latest['Close']:.2f}")
        with col2:
            st.metric("RSI (强弱)", f"{latest['RSI']:.1f}")
        with col3:
            st.markdown(f"### :{signal_color}[{signal_text}]")
            st.caption(f"理由: {signal_reason}")

        # 详细数据
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.info(f"**MACD**: {macd_status} | 柱: {latest['MACD_Hist']:.2f}")
        c2.info(f"**KDJ J值**: {latest['J']:.1f} (J<0:超跌, J>100:超买)")
        c3.info(f"**日期**: {latest.name.strftime('%Y-%m-%d')}")

        # 图表
        st.line_chart(df[['Close']])
        st.caption("股价走势")
        st.line_chart(df[['RSI']])
        st.caption("RSI 走势 (30-70区间)")
        
    else:
        st.error("未找到数据。如果是A股/ETF，请直接输入数字代码（如 600519 或 510300）。")