import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import signal
from scipy.fft import fft, fftfreq
import io
from scipy.io import wavfile

# --- 网页全局设置 ---
st.set_page_config(page_title="DSP 终极沙盒仿真系统", layout="wide")
st.title("🛡️ 数字信号处理：全模块自定义教学仿真平台")
st.markdown("所有模块均支持自定义信号公式输入。支持 `sin`, `cos`, `pi`, `exp`, `abs`, `where` 及变量 `t`。")

# --- 侧边栏导航 ---
st.sidebar.header("🧭 实验选择")
page = st.sidebar.radio("进入实验室：", [
    "🎯 模块一：全能信号沙盒 (时频分析)", 
    "🔥 模块二：IIR vs FIR (相位保真)",
    "🎧 模块三：声学感知 (听觉沙盒)", 
    "🎡 模块四：底层数学 (系统响应)",
    "📡 模块五：通信实战 (自定义眼图)",
    "🛰️ 模块六：基础发射机 (小白版信号成型与调制)",
    "📥 模块七：基础接收机 (小白版抗噪与解调)",
    "🚀 模块八：进阶发射机 (工业级 I/Q 调制慢动作)",
    "🏆 模块九：进阶接收机 (工业级相干解调透视版)"
])
st.sidebar.markdown("---")
st.sidebar.info("👨‍💻 **工程笔记**: 本系统包含从零基础入门到工业级 4G/5G 物理层核心链路的全景仿真。")

# --- 核心工具函数 ---
def parse_signal(formula, t_array):
    safe_dict = {
        'sin': np.sin, 'cos': np.cos, 'pi': np.pi, 't': t_array, 
        'exp': np.exp, 'abs': np.abs, 'np': np, 'where': np.where
    }
    try:
        sig = eval(formula, {"__builtins__": None}, safe_dict)
        return sig if isinstance(sig, np.ndarray) else np.ones_like(t_array) * sig
    except Exception as e:
        st.error(f"⚠️ 公式解析错误: {e}")
        st.stop()

def create_audio_bytes(y, fs):
    y_norm = np.int16((y / (np.max(np.abs(y)) + 1e-6)) * 32767)
    buf = io.BytesIO()
    wavfile.write(buf, int(fs), y_norm)
    return buf.getvalue()

# --- 进阶通信核心算法：根升余弦滤波器 ---
def rrc_filter(N, alpha, sps):
    """生成根升余弦(RRC)滤波器系数"""
    t = np.arange(-N//2, N//2 + 1)
    h = np.zeros(len(t))
    for i in range(len(t)):
        if t[i] == 0:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif alpha != 0 and abs(t[i]) == sps / (4 * alpha):
            h[i] = alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            num = np.sin(np.pi * t[i] * (1 - alpha) / sps) + 4 * alpha * (t[i] / sps) * np.cos(np.pi * t[i] * (1 + alpha) / sps)
            den = np.pi * t[i] * (1 - (4 * alpha * t[i] / sps)**2) / sps
            h[i] = num / (den + 1e-8)
    return h

# ==========================================
# 模块一：时频双析沙盒
# ==========================================
if page == "🎯 模块一：全能信号沙盒 (时频分析)":
    st.header("1️⃣ 时频实验室：观察滤波器的能量截断")
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("配置信号与滤波")
        formula = st.text_input("信号公式：", value="sin(2*np.pi*5*t) + 0.5*sin(2*np.pi*45*t)")
        f_type = st.selectbox("滤波器类型", ["低通", "高通", "带通", "带阻"])
        order = st.slider("阶数", 1, 10, 4)
        fs = 200.0
        cutoff = st.slider("截止频率范围 (Hz)", 1.0, 90.0, (15.0, 35.0)) if "带" in f_type else st.slider("截止频率 (Hz)", 1.0, 90.0, 20.0)

    with col2:
        t = np.arange(0, 1.0, 1.0/fs)
        sig = parse_signal(formula, t)
        nyq = 0.5 * fs
        Wn = [c/nyq for c in cutoff] if isinstance(cutoff, tuple) else cutoff/nyq
        b, a = signal.butter(order, Wn, btype='low' if '低通' in f_type else 'high' if '高通' in f_type else 'bandpass' if '带通' in f_type else 'bandstop')
        filtered = signal.filtfilt(b, a, sig)
        N = len(t)
        xf = fftfreq(N, 1/fs)[:N//2]
        yf_orig = np.abs(fft(sig)[:N//2]) * 2 / N
        yf_filt = np.abs(fft(filtered)[:N//2]) * 2 / N
        fig = make_subplots(rows=2, cols=1, subplot_titles=("时域图", "频域图"))
        fig.add_trace(go.Scatter(x=t, y=sig, name="原始信号", line=dict(color='lightgrey')), 1, 1)
        fig.add_trace(go.Scatter(x=t, y=filtered, name="滤波输出", line=dict(color='#0078D7')), 1, 1)
        fig.add_trace(go.Bar(x=xf, y=yf_orig, name="原始谱", marker_color='lightgrey', opacity=0.5), 2, 1)
        fig.add_trace(go.Bar(x=xf, y=yf_filt, name="滤波谱", marker_color='#0078D7'), 2, 1)
        fig.update_xaxes(range=[0, 100], row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块二：相位保真沙盒
# ==========================================
elif page == "🔥 模块二：IIR vs FIR (相位保真)":
    st.header("2️⃣ 相位实验室：波形形状的真假美猴王")
    col1, col2 = st.columns([1, 2.5])
    with col1:
        formula = st.text_input("测试信号公式：", value="sin(2*np.pi*10*t) + 1/3*sin(2*np.pi*30*t)")
        cutoff = st.slider("截止频率 (Hz)", 5.0, 200.0, 60.0)
        view = st.radio("切换视角：", ["时域形状对比", "相频曲线对比"])
    with col2:
        fs = 1000.0
        t = np.arange(0, 0.1, 1.0/fs)
        sig = parse_signal(formula, t)
        nyq = 0.5 * fs
        b_i, a_i = signal.butter(4, cutoff/nyq)
        b_f = signal.firwin(51, cutoff/nyq)
        out_i = signal.lfilter(b_i, a_i, sig)
        out_f = signal.lfilter(b_f, 1.0, sig)
        if "时域" in view:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=sig, name="原始", line=dict(color='lightgrey', dash='dash')))
            fig.add_trace(go.Scatter(x=t, y=out_i, name="IIR (波形扭曲)", line=dict(color='red')))
            fig.add_trace(go.Scatter(x=t-25/fs, y=out_f, name="FIR (形状保真)", line=dict(color='green')))
            st.plotly_chart(fig, use_container_width=True)
        else:
            w_i, h_i = signal.freqz(b_i, a_i); w_f, h_f = signal.freqz(b_f, 1.0)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=w_i*fs/(2*np.pi), y=np.unwrap(np.angle(h_i)), name="IIR 相位(弯曲)", line=dict(color='red')))
            fig.add_trace(go.Scatter(x=w_f*fs/(2*np.pi), y=np.unwrap(np.angle(h_f)), name="FIR 相位(直线)", line=dict(color='green')))
            st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块三：声学感知沙盒
# ==========================================
elif page == "🎧 模块三：声学感知 (听觉沙盒)":
    st.header("3️⃣ 声学实验室：自定义你的合成器声音")
    col1, col2 = st.columns([1, 2.5])
    with col1:
        formula = st.text_input("音频公式：", value="sin(2*np.pi*440*t) + 0.3*sin(2*np.pi*2000*t)")
        a_cutoff = st.slider("截止频率 (Hz)", 200, 3500, 1000)
        a_filt = st.selectbox("滤波策略", ["低通 (干掉高频)", "高通 (干掉低频)"])
    with col2:
        fs_a = 8000.0
        t_a = np.arange(0, 1.5, 1.0/fs_a)
        sig_a = parse_signal(formula, t_a)
        b_a, a_a = signal.butter(4, a_cutoff/(fs_a/2), btype='low' if '低通' in a_filt else 'high')
        filtered_a = signal.filtfilt(b_a, a_a, sig_a)
        st.write("🔊 滤波前声音：")
        st.audio(create_audio_bytes(sig_a, fs_a), format='audio/wav')
        st.write("🔊 滤波后声音：")
        st.audio(create_audio_bytes(filtered_a, fs_a), format='audio/wav')

# ==========================================
# 模块四：系统响应沙盒
# ==========================================
elif page == "🎡 模块四：底层数学 (系统响应)":
    st.header("4️⃣ 数学实验室：零极点分布对自定义信号的影响")
    col1, col2 = st.columns([1, 2.5])
    with col1:
        f_ord = st.slider("滤波器阶数", 2, 20, 6)
        f_cut = st.slider("归一化截止频率", 0.05, 0.95, 0.2)
        formula = st.text_input("测试信号公式：", value="sin(2*np.pi*15*t)")
    with col2:
        b, a = signal.butter(f_ord, f_cut)
        z, p, k = signal.tf2zpk(b, a)
        fs_z = 200.0; t_z = np.arange(0, 0.5, 1.0/fs_z)
        sig_z = parse_signal(formula, t_z)
        resp_z = signal.lfilter(b, a, sig_z)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Z平面零极点图", "系统实时输出波形"))
        theta = np.linspace(0, 2*np.pi, 100)
        fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines', name='单位圆', line=dict(color='black', dash='dash')), 1, 1)
        fig.add_trace(go.Scatter(x=np.real(z), y=np.imag(z), mode='markers', name='零点', marker=dict(symbol='circle-open', size=10, color='blue')), 1, 1)
        fig.add_trace(go.Scatter(x=np.real(p), y=np.imag(p), mode='markers', name='极点', marker=dict(symbol='x', size=10, color='red')), 1, 1)
        fig.add_trace(go.Scatter(x=t_z, y=sig_z, name="输入", line=dict(color='lightgrey')), 1, 2)
        fig.add_trace(go.Scatter(x=t_z, y=resp_z, name="输出", line=dict(color='orange')), 1, 2)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块五：通信自定义沙盒
# ==========================================
elif page == "📡 模块五：通信实战 (自定义眼图)":
    st.header("5️⃣ 通信实验室：自定义码流的眼图分析")
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.markdown("矩形脉冲 `where(abs(t)<0.5, 1.0, 0.0)`，或半正弦脉冲 `cos(np.pi*t/2)`。")
        formula = st.text_input("码元脉冲形状公式：", value="where(abs(t)<0.5, 1.0, 0.0)") 
        noise = st.slider("信道高斯噪声", 0.0, 0.5, 0.05)
    with col2:
        sps = 40; num_bits = 100
        t_pulse = np.linspace(-1, 1, sps)
        pulse_shape = parse_signal(formula, t_pulse)
        bits = np.random.randint(0, 2, num_bits) * 2 - 1
        sig_comm = np.zeros(num_bits * sps)
        for i, bit in enumerate(bits):
            sig_comm[i*sps : (i+1)*sps] = bit * pulse_shape
        rx_sig = sig_comm + np.random.normal(0, noise, len(sig_comm))
        b_f = signal.firwin(41, 0.25)
        sig_f = signal.lfilter(b_f, 1.0, rx_sig)
        fig = go.Figure()
        for i in range(10, 50):
            idx = 20 + i*sps
            fig.add_trace(go.Scatter(y=sig_f[idx:idx+sps*2], mode='lines', line=dict(color='rgba(0,120,215,0.2)'), showlegend=False))
        fig.update_layout(title="自定义眼图", height=500)
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块六：基础发射机 (小白版)
# ==========================================
elif page == "🛰️ 模块六：基础发射机 (小白版信号成型与调制)":
    st.header("6️⃣ 发射机 (Tx)：数字是怎么变成射频波形的？")
    st.markdown("极其直观的一维传输演示：**比特输入 $\\rightarrow$ 符号映射 $\\rightarrow$ 窗函数滤波成型 $\\rightarrow$ 射频载波调制**。")
    
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("1. 信号源与调制方式")
        user_bits = st.text_input("输入要发送的数字比特流：", value="10110100")
        mod_type = st.radio("选择射频调制方式：", ["BPSK (相位调制)", "ASK (振幅调制/OOK)", "FSK (频率调制)"])
        
        st.markdown("---")
        st.subheader("2. 脉冲成型滤波器 (基带)")
        win_type = st.selectbox("选择 FIR 窗函数类型：", ["hamming (海明窗)", "hann (汉宁窗)", "blackman (布莱克曼窗)", "boxcar (矩形窗)"])
        win_actual = win_type.split(" ")[0] 
        cutoff_bw = st.slider("滤波器归一化带宽 (越小波形越平缓)", 0.05, 0.5, 0.15)

        st.markdown("---")
        st.subheader("3. 射频载波 (频带)")
        fc = st.slider("载波频率 (改变电磁波的密集度)", 2, 20, 8)
        
    with col2:
        if not all(c in '01' for c in user_bits):
            st.error("⚠️ 比特流只能包含 '0' 和 '1' 喔！请检查输入。")
            st.stop()
            
        bits_array = np.array([int(b) for b in user_bits])
        if "ASK" in mod_type:
            symbols = bits_array  
        else:
            symbols = 2 * bits_array - 1  
        
        sps = 40  
        up_sampled = np.zeros(len(symbols) * sps)
        up_sampled[::sps] = symbols
        
        numtaps = 81
        b_fir = signal.firwin(numtaps, cutoff_bw, window=win_actual)
        tx_waveform = signal.lfilter(b_fir, 1.0, up_sampled)
        
        t_array = np.arange(len(tx_waveform)) / sps  
        
        if "BPSK" in mod_type or "ASK" in mod_type:
            carrier = np.cos(2 * np.pi * fc * t_array)
            rf_waveform = tx_waveform * carrier
        else:
            f_dev = fc / 2.0  
            phase = np.cumsum(2 * np.pi * (fc + f_dev * tx_waveform) / sps)
            rf_waveform = np.cos(phase)
        
        fig = make_subplots(rows=4, cols=1, 
                            subplot_titles=("Step 1: 符号映射 (数字比特 -> 物理电平)", 
                                            "Step 2: 滤波器冲激响应 (决定波形的平滑度)", 
                                            "Step 3: 连续物理波形 (基带传输)",
                                            f"Step 4: 高频射频波形 ({mod_type.split(' ')[0]}调制)"))
        
        symbol_x = np.arange(0, len(symbols) * sps, sps)
        time_x = np.arange(len(tx_waveform))

        fig.add_trace(go.Scatter(x=symbol_x, y=symbols, mode='markers+lines', line=dict(dash='dot', color='lightgrey'), marker=dict(symbol='circle', size=8, color='red'), name="冲激符号"), row=1, col=1)
        fig.add_trace(go.Scatter(y=b_fir, mode='lines', line=dict(color='orange'), name="FIR 系数"), row=2, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=tx_waveform, mode='lines', line=dict(color='#0078D7'), name="基带波形"), row=3, col=1)
        fig.add_trace(go.Scatter(x=symbol_x + numtaps//2, y=symbols, mode='markers', marker=dict(symbol='x', size=10, color='red'), name="原符号中心"), row=3, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=rf_waveform, mode='lines', line=dict(color='purple', width=1.5), name="射频电磁波"), row=4, col=1)
        
        if "BPSK" in mod_type or "ASK" in mod_type:
            fig.add_trace(go.Scatter(x=time_x, y=tx_waveform, mode='lines', line=dict(color='rgba(0,120,215,0.4)', dash='dash'), name="上包络"), row=4, col=1)
            fig.add_trace(go.Scatter(x=time_x, y=-tx_waveform, mode='lines', line=dict(color='rgba(0,120,215,0.4)', dash='dash'), name="下包络"), row=4, col=1)
        else:
            fig.add_trace(go.Scatter(x=time_x, y=np.ones_like(tx_waveform), mode='lines', line=dict(color='rgba(0,120,215,0.4)', dash='dash'), name="恒定上包络"), row=4, col=1)
            fig.add_trace(go.Scatter(x=time_x, y=-np.ones_like(tx_waveform), mode='lines', line=dict(color='rgba(0,120,215,0.4)', dash='dash'), name="恒定下包络"), row=4, col=1)

        fig.update_layout(height=900, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块七：基础接收机 (小白版)
# ==========================================
elif page == "📥 模块七：基础接收机 (小白版抗噪与解调)":
    st.header("7️⃣ 接收机 (Rx)：如何在嘈杂的噪声中找回数据？")
    st.markdown("最经典的 BPSK 解调四步曲：**带噪波形 $\\rightarrow$ 本振乘法(频谱搬移) $\\rightarrow$ 低通滤波(恢复平滑基带) $\\rightarrow$ 抽样判决**。")
    
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("🌩️ 模拟传输环境")
        user_bits = st.text_input("发送的已知比特流：", value="10110100")
        st.info("注：为方便小白理解解调原理，本模块统一采用最经典的 **BPSK 相位调制** 流程进行演示。")
        
        st.markdown("---")
        st.subheader("📻 接收机参数")
        fc = st.slider("本地振荡器频率 (必须与发射端一致)", 2, 20, 8)
        noise_std = st.slider("🌪️ 信道高斯噪声强度", 0.0, 1.5, 0.4)
        
    with col2:
        if not all(c in '01' for c in user_bits):
            st.error("⚠️ 只能输入0和1喔！")
            st.stop()
            
        # === 后台生成发射信号 ===
        bits_array = np.array([int(b) for b in user_bits])
        symbols = 2 * bits_array - 1  
        sps = 40  
        up_sampled = np.zeros(len(symbols) * sps)
        up_sampled[::sps] = symbols
        numtaps = 81
        b_fir = signal.firwin(numtaps, 0.15, window='hamming')
        tx_waveform = signal.lfilter(b_fir, 1.0, up_sampled)
        t_array = np.arange(len(tx_waveform)) / sps
        tx_rf = tx_waveform * np.cos(2 * np.pi * fc * t_array) 
        
        # === 接收端流程 ===
        noise = np.random.normal(0, noise_std, len(tx_rf))
        rx_rf = tx_rf + noise  
        mixer_out = rx_rf * np.cos(2 * np.pi * fc * t_array)
        rx_baseband = signal.lfilter(b_fir, 1.0, mixer_out) * 2
        delay = numtaps  
        rx_sampled = rx_baseband[delay::sps]
        rec_bits = (rx_sampled > 0).astype(int)
        
        fig = make_subplots(rows=4, cols=1, 
                            subplot_titles=("1. 天线接收到的带噪射频波形 (完全看不出里面藏了什么)", 
                                            "2. 乘法器输出 (乘以本地载波，出现大量高频毛刺)",
                                            "3. 奇迹时刻：通过低通滤波器后，完美滤除毛刺，恢复基带波形！", 
                                            "4. 抽样判决点 (红X) 与 原始发射比特比对"))
        
        time_x = np.arange(len(rx_rf))
        sample_x = np.arange(delay, delay + len(rx_sampled)*sps, sps)
        
        fig.add_trace(go.Scatter(x=time_x, y=rx_rf, mode='lines', line=dict(color='purple', width=1), name="带噪射频"), row=1, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=mixer_out, mode='lines', line=dict(color='lightgrey'), name="乘法器输出"), row=2, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=tx_waveform, mode='lines', line=dict(color='rgba(0,120,215,0.3)', dash='dash'), name="发射端原始波形"), row=3, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=rx_baseband, mode='lines', line=dict(color='red', width=2), name="低通滤波恢复波形"), row=3, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=rx_baseband, mode='lines', line=dict(color='red', width=1), showlegend=False), row=4, col=1)
        fig.add_trace(go.Scatter(x=sample_x, y=rx_sampled, mode='markers', marker=dict(color='black', size=12, symbol='x'), name="实际抽样点"), row=4, col=1)
        fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="green", row=4, col=1)

        fig.update_layout(height=900, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
        
        total_err = np.sum(bits_array[:len(rec_bits)] != rec_bits)
        if total_err == 0:
            st.success(f"✅ 解调完美！发送比特 {bits_array} $\\rightarrow$ 接收比特 {rec_bits}。无一错漏！")
        else:
            st.error(f"❌ 哎呀，噪声太大了！发送了 {len(bits_array)} 个比特，错了 {total_err} 个。试试把噪声调小点？")

# ==========================================
# 模块八：进阶发射机 (工业级 I/Q 调制慢动作)
# ==========================================
elif page == "🚀 模块八：进阶发射机 (工业级 I/Q 调制慢动作)":
    st.header("8️⃣ 进阶发射机 (Tx)：硬核数学的慢动作拆解")
    st.markdown("彻底砸碎黑盒：**I/Q 分流 $\\rightarrow$ 单个波纹生成与垂直叠加 (卷积的本质) $\\rightarrow$ 正交载波相乘运算**。")
    
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("📡 发射机参数")
        # 统一默认比特流：10110010 (8 bits)
        user_bits = st.text_input("输入偶数个比特流 (为了看清波纹，建议不要太长)：", value="10110010")
        alpha = st.slider("RRC 滤波器滚降系数 (Alpha)", 0.0, 1.0, 0.3)
        # 为防止高频别名，提升底层采样率
        fc = st.slider("射频载波频率 (Hz)", 5, 18, 8)
        
    with col2:
        if len(user_bits) % 2 != 0 or not all(c in '01' for c in user_bits):
            st.error("⚠️ QPSK 调制需要偶数个 '0' 或 '1'，请补齐比特流！")
            st.stop()
            
        # ==================== 第 1 步：I/Q 分流展示 ====================
        bits_array = np.array([int(b) for b in user_bits])
        I_bits = bits_array[0::2]
        Q_bits = bits_array[1::2]
        
        st.markdown("### 🔍 第 1 步：单车道变双车道 (I/Q 分流)")
        st.info(f"**原始输入比特：** `{' '.join(user_bits)}`  \n"
                f"🔴 **I 路 (横坐标/东西向) 分得比特：** `{' '.join(map(str, I_bits))}` $\\rightarrow$ 映射为电平：`{' '.join(map(str, 2*I_bits-1))}`  \n"
                f"🔵 **Q 路 (纵坐标/南北向) 分得比特：** `{' '.join(map(str, Q_bits))}` $\\rightarrow$ 映射为电平：`{' '.join(map(str, 2*Q_bits-1))}`")
        
        # ==================== 第 2 步：手动实现脉冲成型 (插杆子套波纹) ====================
        I_sym = 2 * I_bits - 1
        Q_sym = 2 * Q_bits - 1
        
        sps = 40  # 提升到40，防2fc混叠
        numtaps = 120
        h_rrc = rrc_filter(numtaps, alpha, sps)
        
        total_len = len(I_sym) * sps + numtaps + 1
        
        I_ripples = np.zeros((len(I_sym), total_len))
        Q_ripples = np.zeros((len(Q_sym), total_len))
        
        for i in range(len(I_sym)):
            start_idx = i * sps
            end_idx = start_idx + len(h_rrc)
            I_ripples[i, start_idx:end_idx] = I_sym[i] * h_rrc
            Q_ripples[i, start_idx:end_idx] = Q_sym[i] * h_rrc
            
        I_sum = np.sum(I_ripples, axis=0)
        Q_sum = np.sum(Q_ripples, axis=0)
        
        # ==================== 第 3 步：正交载波相乘数学过程 ====================
        t_array = np.arange(total_len) / sps
        
        I_rf_part = I_sum * np.cos(2 * np.pi * fc * t_array)
        Q_rf_part = Q_sum * (-np.sin(2 * np.pi * fc * t_array))
        
        tx_rf_final = I_rf_part + Q_rf_part
        
        # ==================== 绘图展示 ====================
        fig = make_subplots(rows=4, cols=2, 
                            specs=[[{"colspan": 2}, None], 
                                   [{"colspan": 2}, None],
                                   [{"colspan": 2}, None],
                                   [{}, {}]],
                            subplot_titles=("第 2 步 (I路)：插杆子套波纹，垂直相加生成 I线 (红线)", 
                                            "第 2 步 (Q路)：插杆子套波纹，垂直相加生成 Q线 (蓝线)",
                                            "第 3 步：正交载波相乘与叠加 (I线×Cos + Q线×-Sin = 最终紫线)",
                                            "RRC 滤波器冲激响应 (画波形的'画笔')",
                                            "发射端星座图 (打靶点)"))
        
        time_x = np.arange(total_len)
        sym_x = np.arange(len(I_sym)) * sps + numtaps//2 
        
        # --- 图 1：I路的慢动作 ---
        fig.add_trace(go.Scatter(x=sym_x, y=I_sym, mode='markers', marker=dict(color='black', symbol='x', size=10), name="I路电线杆"), row=1, col=1)
        for i in range(len(I_sym)):
            fig.add_trace(go.Scatter(x=time_x, y=I_ripples[i], mode='lines', line=dict(color='rgba(255,0,0,0.3)', dash='dash'), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=I_sum, mode='lines', line=dict(color='red', width=3), name="叠加后的 I线"), row=1, col=1)

        # --- 图 2：Q路的慢动作 ---
        fig.add_trace(go.Scatter(x=sym_x, y=Q_sym, mode='markers', marker=dict(color='black', symbol='x', size=10), name="Q路电线杆"), row=2, col=1)
        for i in range(len(Q_sym)):
            fig.add_trace(go.Scatter(x=time_x, y=Q_ripples[i], mode='lines', line=dict(color='rgba(0,0,255,0.3)', dash='dash'), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=Q_sum, mode='lines', line=dict(color='blue', width=3), name="叠加后的 Q线"), row=2, col=1)

        # --- 图 3：正交载波相乘过程 ---
        fig.add_trace(go.Scatter(x=time_x, y=I_rf_part, mode='lines', line=dict(color='rgba(255,0,0,0.4)'), name="I线 × Cos"), row=3, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=Q_rf_part, mode='lines', line=dict(color='rgba(0,0,255,0.4)'), name="Q线 × -Sin"), row=3, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=tx_rf_final, mode='lines', line=dict(color='purple', width=2), name="最终发射射频波形"), row=3, col=1)

        # --- 图 4 (左)：RRC 滤波器形状 ---
        fig.add_trace(go.Scatter(y=h_rrc, mode='lines', line=dict(color='orange'), name="RRC系数"), row=4, col=1)

        # --- 图 4 (右)：带有明确坐标轴的星座图 ---
        fig.add_trace(go.Scatter(x=I_sym, y=Q_sym, mode='markers', marker=dict(color='green', size=15), name="Tx 星座点"), row=4, col=2)
        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray", row=4, col=2)
        fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray", row=4, col=2)

        fig.update_layout(height=1100, hovermode="x unified")
        fig.update_xaxes(title_text="I路 (横坐标)", range=[-2, 2], row=4, col=2)
        fig.update_yaxes(title_text="Q路 (纵坐标)", range=[-2, 2], row=4, col=2)
        
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 模块九：进阶接收机 (工业级相干解调透视版)
# ==========================================
elif page == "🏆 模块九：进阶接收机 (工业级相干解调透视版)":
    st.header("9️⃣ 进阶接收机 (Rx)：深入骨髓的匹配滤波艺术")
    st.markdown("和发射机完美对称：**信道带噪波形 $\\rightarrow$ 乘以Cos/-Sin (产生高频杂波) $\\rightarrow$ RRC匹配滤波频域透视 (见证奇迹抹平毛刺) $\\rightarrow$ 零误码采样判决**。")
    
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("🌩️ 模拟传输环境")
        # 统一默认比特流：10110010 (8 bits)
        user_bits = st.text_input("发送的已知比特流 (用于比对)：", value="10110010")
        alpha = st.slider("收发端匹配 RRC Alpha (需与发射端一致)", 0.0, 1.0, 0.3)
        fc = st.slider("接收端本振频率 (需与发射端一致)", 5, 18, 8)
        noise_std = st.slider("🌪️ 信道高斯噪声强度", 0.0, 1.5, 0.4)
        
        st.markdown("---")
        st.markdown("""
        **🔍 深入剖析：匹配滤波的四大神级作用**
        1. **滤除高频**：精准切掉乘法器产生的 $2f_c$ 倍频杂波。
        2. **压制噪声**：极大限度滤除带外白噪声，净化基带。
        3. **消除 ISI**：接收端 RRC × 发射端 RRC = 完美 RC 升余弦，波形在采样点精准过零不干扰！
        4. **最大信噪比**：波形完全匹配，在最佳采样点榨取每一滴信号能量。
        """)
        
    with col2:
        if len(user_bits) % 2 != 0 or not all(c in '01' for c in user_bits):
            st.error("⚠️ 需偶数个比特！")
            st.stop()
            
        # === 后台隐式生成发射信号 ===
        bits_array = np.array([int(b) for b in user_bits])
        I_bits = bits_array[0::2]; Q_bits = bits_array[1::2]
        I_sym = 2 * I_bits - 1; Q_sym = 2 * Q_bits - 1
        
        sps = 40  # 同样升到40，保证2fc频谱不混叠
        numtaps = 120
        h_rrc = rrc_filter(numtaps, alpha, sps)
        
        total_len = len(I_sym) * sps + numtaps + 1
        I_ripples = np.zeros((len(I_sym), total_len))
        Q_ripples = np.zeros((len(Q_sym), total_len))
        for i in range(len(I_sym)):
            start_idx = i * sps
            end_idx = start_idx + len(h_rrc)
            I_ripples[i, start_idx:end_idx] = I_sym[i] * h_rrc
            Q_ripples[i, start_idx:end_idx] = Q_sym[i] * h_rrc
        I_tx = np.sum(I_ripples, axis=0)
        Q_tx = np.sum(Q_ripples, axis=0)
        
        t_array = np.arange(total_len) / sps
        tx_rf = I_tx * np.cos(2 * np.pi * fc * t_array) - Q_tx * np.sin(2 * np.pi * fc * t_array)
        
        # ==================== 接收端流程 ====================
        # 1. 经过带噪信道
        noise = np.random.normal(0, noise_std, len(tx_rf))
        rx_rf = tx_rf + noise  
        
        # 2. 相干解调 (正交分离下变频，未滤波)
        I_mix = rx_rf * np.cos(2 * np.pi * fc * t_array)
        Q_mix = rx_rf * (-np.sin(2 * np.pi * fc * t_array))
        
        # 3. 匹配滤波 (见证奇迹：抹平高频毛刺)
        I_rx = signal.lfilter(h_rrc, 1.0, I_mix)
        Q_rx = signal.lfilter(h_rrc, 1.0, Q_mix)
        
        # === 新增：频域 FFT 透视计算 ===
        N_fft = len(I_mix)
        freqs = fftfreq(N_fft, d=1/sps)
        pos_idx = freqs >= 0
        freqs_pos = freqs[pos_idx]
        
        fft_I_mix = np.abs(fft(I_mix))[pos_idx] * 2 / N_fft
        fft_I_rx = np.abs(fft(I_rx))[pos_idx] * 2 / N_fft
        
        # 画出匹配滤波器在频域的“模具”形状
        H_rrc_fft = np.abs(fft(h_rrc, n=N_fft))[pos_idx]
        H_rrc_plot = H_rrc_fft / np.max(H_rrc_fft) * np.max(fft_I_mix) # 放缩以便在一张图展示
        
        # 4. 最佳采样与硬判决 (彻底修复越界 Bug)
        delay = numtaps 
        # 严格控制采样数量刚好等于发送比特数
        sample_x = delay + np.arange(len(I_sym)) * sps
        
        I_sampled = I_rx[sample_x]
        Q_sampled = Q_rx[sample_x]
        
        I_rec = (I_sampled > 0).astype(int)
        Q_rec = (Q_sampled > 0).astype(int)
        
        # ==================== 绘图展示 ====================
        st.markdown("### 🔍 接收端解调实况：见证匹配滤波的魔法")
        
        fig = make_subplots(rows=5, cols=2, 
                            specs=[[{"colspan": 2}, None], 
                                   [{"colspan": 2}, None],
                                   [{"colspan": 2}, None],
                                   [{"colspan": 2}, None],
                                   [{}, {}]],
                            subplot_titles=("第 1 步：天线接收到的带噪射频电磁波 (紫线)", 
                                            "第 2 步 (时域)：相干相乘后充满高频毛刺与噪声的 I路混合信号",
                                            "第 3 步 (频域透视)：匹配滤波到底滤掉了什么？(极其直观的切蛋糕过程)",
                                            "第 4 步 (时域)：匹配滤波见证奇迹！(滤除毛刺恢复完美基带) + 最佳采样点(X)",
                                            "接收端 RRC 匹配滤波器 (时域钥匙)",
                                            "接收端带噪星座图 (打靶判决)"))
        
        time_x = np.arange(len(rx_rf))
        
        # 图1：带噪接收波形
        fig.add_trace(go.Scatter(x=time_x, y=rx_rf, mode='lines', line=dict(color='purple', width=1.5), name="Rx带噪射频"), row=1, col=1)
        
        # 图2：混频后的未滤波信号 (全是毛刺)
        fig.add_trace(go.Scatter(x=time_x, y=I_mix, mode='lines', line=dict(color='rgba(255,0,0,0.4)', width=1), name="I路未滤波杂波"), row=2, col=1)
        
        # 图3 (核心突破)：频域透视
        fig.add_trace(go.Scatter(x=freqs_pos, y=fft_I_mix, mode='lines', fill='tozeroy', line=dict(color='lightgrey'), name="滤波前频谱(含噪及2fc)"), row=3, col=1)
        fig.add_trace(go.Scatter(x=freqs_pos, y=H_rrc_plot, mode='lines', line=dict(color='orange', width=2, dash='dash'), name="RRC滤波器的滤网形状"), row=3, col=1)
        fig.add_trace(go.Scatter(x=freqs_pos, y=fft_I_rx, mode='lines', fill='tozeroy', line=dict(color='red'), name="滤波后纯净基带频谱"), row=3, col=1)
        
        # 图4：滤波后的平滑基带线，以及采样点 X
        fig.add_trace(go.Scatter(x=time_x, y=I_rx, mode='lines', line=dict(color='red', width=2), name="恢复的 I线"), row=4, col=1)
        fig.add_trace(go.Scatter(x=time_x, y=Q_rx, mode='lines', line=dict(color='blue', width=2), name="恢复的 Q线"), row=4, col=1)
        fig.add_trace(go.Scatter(x=sample_x, y=I_sampled, mode='markers', marker=dict(color='black', size=12, symbol='x'), name="I路采样点"), row=4, col=1)
        fig.add_trace(go.Scatter(x=sample_x, y=Q_sampled, mode='markers', marker=dict(color='black', size=12, symbol='x'), name="Q路采样点"), row=4, col=1)

        # 图5左：接收端的匹配滤波器(时域)
        fig.add_trace(go.Scatter(y=h_rrc, mode='lines', line=dict(color='orange'), name="RRC系数"), row=5, col=1)

        # 图5右：接收端的带噪星座图
        fig.add_trace(go.Scatter(x=I_sampled, y=Q_sampled, mode='markers', marker=dict(color='purple', size=12), name="Rx 判决前星座点"), row=5, col=2)
        fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="gray", row=5, col=2)
        fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="gray", row=5, col=2)

        # 布局优化
        fig.update_layout(height=1400, hovermode="x unified")
        fig.update_xaxes(title_text="频率 (Hz)", range=[0, 20], row=3, col=1) # 限制X轴看清频段
        fig.update_xaxes(title_text="I路 (同相)", range=[-2, 2], row=5, col=2)
        fig.update_yaxes(title_text="Q路 (正交)", range=[-2, 2], row=5, col=2)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # 最下方的误码统计结果 (严格按源长度对比)
        err_I = np.sum(I_bits != I_rec)
        err_Q = np.sum(Q_bits != Q_rec)
        total_err = err_I + err_Q
        total_bits = len(I_bits) + len(Q_bits)
        
        if total_err == 0:
            st.success(f"✅ 解调完美！传输 {total_bits} 比特，错误 0 个。BER = 0.0000")
        else:
            st.error(f"❌ 出现错码！传输 {total_bits} 比特，错误 {total_err} 个。BER = {total_err/total_bits:.4f}")