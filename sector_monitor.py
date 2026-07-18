import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="US Sector & Holdings RRG", layout="wide")

class RRG_Model:
    def __init__(self):
        self.sectors = {
            'XLK': 'Technology', 'XLF': 'Financials', 'XLV': 'Healthcare',
            'XLY': 'Consumer Discretionary', 'XLP': 'Consumer Staples', 'XLE': 'Energy',
            'XLI': 'Industrials', 'XLU': 'Utilities', 'XLB': 'Materials',
            'XLRE': 'Real Estate', 'XLC': 'Communication Services'
        }
        self.macro_benchmark = 'SPY'
        
        self.macro_color_map = {
            'XLK': '#00d2ff', 'XLF': '#e5e338', 'XLV': '#00d074',
            'XLY': '#d748ff', 'XLP': '#8f68d9', 'XLE': '#ff8142',
            'XLI': '#4182ff', 'XLU': '#00a3cc', 'XLB': '#ffb042',
            'XLRE': '#ff8e8e', 'XLC': '#ff2a55'
        }
        
        self.micro_palette = [
            '#00d2ff', '#e5e338', '#00d074', '#d748ff', '#8f68d9',
            '#ff8142', '#4182ff', '#00a3cc', '#ffb042', '#ff8e8e', '#ff2a55'
        ]

    @st.cache_data(ttl=86400)
    def get_etf_holdings(_self, etf_ticker):
        try:
            ticker = yf.Ticker(etf_ticker)
            funds_data = ticker.get_funds_data()
            if funds_data and hasattr(funds_data, 'top_holdings') and not funds_data.top_holdings.empty:
                return funds_data.top_holdings.index.tolist()[:10]
            return []
        except Exception as e:
            st.error(f"Failed to fetch holdings for {etf_ticker}: {e}")
            return []

    @st.cache_data(ttl=3600)
    def fetch_data(_self, tickers, benchmark):
        all_tickers = tickers + [benchmark]
        end_date = datetime.today().strftime('%Y-%m-%d')
        start_date = (datetime.today() - timedelta(days=180)).strftime('%Y-%m-%d')
        
        try:
            raw_df = yf.download(all_tickers, start=start_date, end=end_date, progress=False)
            if raw_df.empty: return None
            
            if 'Adj Close' in raw_df.columns:
                df = raw_df['Adj Close']
            elif 'Close' in raw_df.columns:
                df = raw_df['Close']
            else:
                df = raw_df
                
            return df.dropna()
        except Exception as e:
            st.error(f"Failed to fetch market data: {e}")
            return None

    def calculate_rrg(self, df, tickers, benchmark, ma_window=14):
        rs_df = df[tickers].divide(df[benchmark], axis=0)
        
        rs_ratio = 100 * (rs_df.ewm(span=ma_window, adjust=False).mean() / rs_df.ewm(span=ma_window*2, adjust=False).mean())
        
        rs_momentum = 100 * (rs_ratio / rs_ratio.ewm(span=ma_window, adjust=False).mean()) - 100
        
        return rs_ratio.dropna(), rs_momentum.dropna()

monitor = RRG_Model()

with st.sidebar:
    st.header("⚙️ RRG Settings")
    
    analysis_mode = st.radio("Analysis Mode", ["Macro (Sectors vs SPY)", "Micro (Holdings vs ETF)"])
    
    selected_etf = None
    if analysis_mode == "Micro (Holdings vs ETF)":
        selected_etf = st.selectbox("Select ETF to Drill-down", list(monitor.sectors.keys()), format_func=lambda x: f"{x} - {monitor.sectors[x]}")
        
    st.markdown("---")
    tail_length = st.slider("Tail Length (Days)", min_value=1, max_value=30, value=8, step=1, help="Number of trailing days for each asset's path.")
    ma_window = st.slider("Smoothing Window (Days)", min_value=5, max_value=60, value=14, step=1, help="Moving average period for RRG calculation (default 14).")
    st.markdown("---")
    st.markdown("**Quadrant Guide:**\n- **Leading**: Strong trend & momentum\n- **Improving**: Weak trend, improving momentum\n- **Weakening**: Strong trend, weakening momentum\n- **Lagging**: Weak trend & momentum")

if analysis_mode == "Macro (Sectors vs SPY)":
    target_tickers = list(monitor.sectors.keys())
    target_benchmark = monitor.macro_benchmark
    names_map = monitor.sectors
    colors_map = monitor.macro_color_map
else:
    with st.spinner(f"Fetching Top 10 Holdings for {selected_etf}..."):
        holdings = monitor.get_etf_holdings(selected_etf)
    
    if not holdings:
        st.warning(f"Could not retrieve holdings for {selected_etf}. Please try another ETF or Macro mode.")
        st.stop()
        
    target_tickers = holdings
    target_benchmark = selected_etf
    names_map = {t: "Holding" for t in holdings}
    colors_map = {t: monitor.micro_palette[i % len(monitor.micro_palette)] for i, t in enumerate(holdings)}

with st.spinner("Computing RRG Model..."):
    df = monitor.fetch_data(target_tickers, target_benchmark)

if df is not None:
    rs_ratio, rs_momentum = monitor.calculate_rrg(df, target_tickers, target_benchmark, ma_window=ma_window)
    
    tail_ratio = rs_ratio.iloc[-tail_length:]
    tail_momentum = rs_momentum.iloc[-tail_length:]
    
    quadrants = {'Leading': [], 'Improving': [], 'Lagging': [], 'Weakening': []}
    
    for ticker in target_tickers:
        if ticker not in tail_ratio.columns:
            continue
        curr_x = tail_ratio[ticker].iloc[-1]
        curr_y = tail_momentum[ticker].iloc[-1]
        
        if curr_x >= 100 and curr_y >= 0:
            quadrants['Leading'].append(ticker)
        elif curr_x < 100 and curr_y >= 0:
            quadrants['Improving'].append(ticker)
        elif curr_x < 100 and curr_y < 0:
            quadrants['Lagging'].append(ticker)
        else:
            quadrants['Weakening'].append(ticker)

    fig = go.Figure()

    x_min, x_max = rs_ratio.iloc[-tail_length:].min().min(), rs_ratio.iloc[-tail_length:].max().max()
    y_min, y_max = rs_momentum.iloc[-tail_length:].min().min(), rs_momentum.iloc[-tail_length:].max().max()
    
    x_dist = max(abs(x_max - 100), abs(100 - x_min))
    y_dist = max(abs(y_max), abs(y_min))
    global_range = max(x_dist, y_dist) * 1.15
    
    if global_range == 0: global_range = 1
    
    x_range = [100 - global_range, 100 + global_range]
    y_range = [-global_range, global_range]

    fig.add_shape(type="rect", x0=100, y0=0, x1=x_range[1], y1=y_range[1], fillcolor="rgba(0, 255, 0, 0.05)", layer="below", line_width=0)
    fig.add_annotation(x=100+global_range*0.5, y=global_range*0.8, text="LEADING", showarrow=False, font=dict(size=24, color="rgba(0, 255, 0, 0.2)"))
    
    fig.add_shape(type="rect", x0=x_range[0], y0=0, x1=100, y1=y_range[1], fillcolor="rgba(0, 150, 255, 0.05)", layer="below", line_width=0)
    fig.add_annotation(x=100-global_range*0.5, y=global_range*0.8, text="IMPROVING", showarrow=False, font=dict(size=24, color="rgba(0, 150, 255, 0.2)"))
    
    fig.add_shape(type="rect", x0=x_range[0], y0=y_range[0], x1=100, y1=0, fillcolor="rgba(255, 0, 0, 0.05)", layer="below", line_width=0)
    fig.add_annotation(x=100-global_range*0.5, y=-global_range*0.8, text="LAGGING", showarrow=False, font=dict(size=24, color="rgba(255, 0, 0, 0.2)"))
    
    fig.add_shape(type="rect", x0=100, y0=y_range[0], x1=x_range[1], y1=0, fillcolor="rgba(255, 255, 0, 0.05)", layer="below", line_width=0)
    fig.add_annotation(x=100+global_range*0.5, y=-global_range*0.8, text="WEAKENING", showarrow=False, font=dict(size=24, color="rgba(255, 255, 0, 0.2)"))

    latest_date_str = df.index[-1].strftime('%Y-%m-%d')
    fig.add_annotation(
        x=0.99, y=0.01, xref='paper', yref='paper',
        xanchor='right', yanchor='bottom',
        text=f"Data as of: {latest_date_str}",
        showarrow=False,
        font=dict(size=14, color="rgba(255, 255, 255, 0.3)")
    )

    for ticker in target_tickers:
        if ticker not in tail_ratio.columns:
            continue
        x_data = tail_ratio[ticker].values
        y_data = tail_momentum[ticker].values
        color = colors_map.get(ticker, '#ffffff')
        
        fig.add_trace(go.Scatter(
            x=x_data, y=y_data,
            mode='lines',
            line=dict(color=color, width=2.5, shape='spline', smoothing=1.3),
            opacity=0.7,
            showlegend=False,
            hoverinfo='skip'
        ))
        
        sub_name = f" ({names_map[ticker]})" if names_map[ticker] != "Holding" else ""
        fig.add_trace(go.Scatter(
            x=[x_data[-1]], y=[y_data[-1]],
            mode='markers+text',
            marker=dict(color=color, size=10, line=dict(color='white', width=1)),
            text=[ticker],
            textposition="top right",
            textfont=dict(color=color, size=12, weight='bold'),
            name=ticker,
            hovertemplate=f"<b>{ticker}{sub_name}</b><br>RS-Ratio: %{{x:.2f}}<br>RS-Mom: %{{y:.2f}}<extra></extra>"
        ))

    title_text = "JdK RS-Ratio vs SPY" if analysis_mode == "Macro (Sectors vs SPY)" else f"JdK RS-Ratio vs {selected_etf}"
    
    fig.update_layout(
        plot_bgcolor='#131318',  
        paper_bgcolor='#131318',
        xaxis=dict(
            title=title_text,
            range=x_range,
            zeroline=True, zerolinecolor='rgba(255,255,255,0.4)', zerolinewidth=1,
            gridcolor='rgba(255,255,255,0.05)'
        ),
        yaxis=dict(
            title="JdK RS-Momentum",
            range=y_range,
            zeroline=True, zerolinecolor='rgba(255,255,255,0.4)', zerolinewidth=1,
            gridcolor='rgba(255,255,255,0.05)',
            scaleanchor="x",  
            scaleratio=1
        ),
        height=800,
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=False
    )

    col_chart, col_legend = st.columns([5, 1], gap="large")
    
    with col_chart:
        st.plotly_chart(fig, use_container_width=True)
        
    with col_legend:
        st.markdown("<br><br>", unsafe_allow_html=True)
        
        def render_legend_group(title, color, tickers):
            html = f"<div style='margin-bottom:20px;'> <h4 style='color:{color}; margin-bottom:10px;'>{title}</h4>"
            for t in tickers:
                t_color = colors_map.get(t, '#fff')
                sub_name = f" {names_map[t]}" if names_map[t] != "Holding" else ""
                html += f"<div style='display:flex; align-items:center; margin-bottom:5px;'>"
                html += f"<div style='width:10px; height:10px; border-radius:50%; background-color:{t_color}; margin-right:8px;'></div>"
                html += f"<span style='color:#ddd; font-size:14px;'>{t}{sub_name}</span>"
                html += f"</div>"
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)
            
        render_legend_group("Leading", "#00d074", quadrants['Leading'])
        render_legend_group("Improving", "#00d2ff", quadrants['Improving'])
        render_legend_group("Weakening", "#ffb042", quadrants['Weakening'])
        render_legend_group("Lagging", "#ff2a55", quadrants['Lagging'])

else:
    st.info("Failed to load data.")
