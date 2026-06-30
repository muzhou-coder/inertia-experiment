import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import math
import json
from datetime import datetime

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="刚体转动惯量测量系统",
    page_icon="⚙️",
    layout="wide"
)

# ==================== 工具函数 ====================

def calculate_alpha(N, t):
    """计算角加速度 alpha = 4πN / t²"""
    if t == 0:
        return 0
    return (4 * math.pi * N) / (t ** 2)

def calculate_J(m, r, alpha_acc, M_mu):
    """
    精确公式计算转动惯量
    J = [m(g - r*alpha) * r - M_mu] / alpha
    """
    g = 9.8
    numerator = m * (g - r * alpha_acc) * r - M_mu
    if alpha_acc == 0:
        return 0
    return numerator / alpha_acc

def calculate_theoretical(mass, shape, *dims):
    """计算理论转动惯量"""
    if shape == '圆盘':
        R = dims[0]
        return 0.5 * mass * R**2
    elif shape == '圆环':
        R_in, R_out = dims[0], dims[1]
        return 0.5 * mass * (R_in**2 + R_out**2)
    elif shape == '圆柱':
        R = dims[0]
        return 0.5 * mass * R**2
    return 0

def linear_fit(x_list, y_list):
    """最小二乘法直线拟合"""
    n = len(x_list)
    if n < 2:
        return 0, 0, 0, 0, 0
    
    x_arr = np.array(x_list)
    y_arr = np.array(y_list)
    
    sum_x = np.sum(x_arr)
    sum_y = np.sum(y_arr)
    sum_xy = np.sum(x_arr * y_arr)
    sum_x2 = np.sum(x_arr * x_arr)
    
    denominator = n * sum_x2 - sum_x ** 2
    if denominator == 0:
        return 0, 0, 0, 0, 0
    
    k = (n * sum_xy - sum_x * sum_y) / denominator
    b = (sum_x2 * sum_y - sum_x * sum_xy) / denominator
    
    # 相关系数
    avg_y = np.mean(y_arr)
    ss_tot = np.sum((y_arr - avg_y) ** 2)
    ss_res = np.sum((y_arr - (k * x_arr + b)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0
    
    # 标准差
    std_k = math.sqrt(ss_res / (n - 2) / (sum_x2 - sum_x**2/n)) if n > 2 else 0
    std_b = math.sqrt(ss_res / (n - 2) * sum_x2 / denominator) if n > 2 else 0
    
    return k, b, r_squared, std_k, std_b

# ==================== 侧边栏 - 实验参数 ====================
st.sidebar.header("📋 实验基本参数")
st.sidebar.markdown("---")

m_mass = st.sidebar.number_input(
    "砝码质量 m (kg)",
    min_value=0.001, value=0.050, step=0.001, format="%.3f"
)
r_radius = st.sidebar.number_input(
    "塔轮半径 r (m)",
    min_value=0.001, value=0.015, step=0.001, format="%.3f"
)

g = 9.8  # 重力加速度

st.sidebar.markdown("---")
st.sidebar.info(
    "**使用说明**\n\n"
    "1. 先在左侧设置基本参数\n"
    "2. 按顺序完成三个选项卡\n"
    "3. 可保存/加载实验数据"
)

# 数据持久化
st.sidebar.markdown("---")
st.sidebar.subheader("💾 数据管理")

# 保存数据按钮
if st.sidebar.button("📥 保存当前实验数据"):
    # 保存逻辑在后面
    st.session_state['save_requested'] = True

# 加载数据
uploaded_file = st.sidebar.file_uploader(
    "📤 加载实验数据",
    type=['json'],
    help="上传之前保存的 .json 实验数据文件"
)

if uploaded_file is not None:
    data = json.load(uploaded_file)
    st.session_state['loaded_data'] = data
    st.sidebar.success("数据加载成功！")

# ==================== 主页面 ====================
st.title("⚙️ 刚体转动惯量测量系统")
st.markdown("**基于恒力矩转动法 | 大学物理实验数据处理平台**")
st.markdown("---")

# 创建三个选项卡
tab1, tab2, tab3 = st.tabs([
    "🔬 步骤一：空载测量",
    "📐 步骤二：物体测量",
    "📊 步骤三：平行轴定理验证"
])

# ==================== 选项卡1：空载测量 ====================
with tab1:
    st.header("测量空载转动惯量 J₀")
    st.markdown("*载物盘上不放任何被测物体*")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("空载减速过程")
        n_groups_dec = st.number_input(
            "减速测量组数", min_value=1, max_value=10, value=3, key="dec_groups"
        )
        
        dec_data = []
        for i in range(n_groups_dec):
            st.markdown(f"**第 {i+1} 组**")
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                N_dec = st.number_input(
                    f"圈数 N", min_value=1.0, value=3.0, step=0.5, key=f"N_dec_{i}"
                )
            with sub_col2:
                t_dec = st.number_input(
                    f"时间 t (s)", min_value=0.001, value=5.0, step=0.01, key=f"t_dec_{i}"
                )
            dec_data.append((N_dec, t_dec))
        
        if st.button("计算空载减速角加速度", key="calc_dec"):
            alphas_dec = []
            for N, t in dec_data:
                a = calculate_alpha(N, t)
                alphas_dec.append(a)
            
            alpha_dec_avg = np.mean(alphas_dec)
            alpha_dec_std = np.std(alphas_dec, ddof=1) if len(alphas_dec) > 1 else 0
            
            st.session_state['alpha_dec_avg'] = alpha_dec_avg
            st.session_state['alpha_dec_std'] = alpha_dec_std
            
            st.success(f"α_dec = {alpha_dec_avg:.4f} ± {alpha_dec_std:.4f} rad/s²")
    
    with col2:
        st.subheader("空载加速过程")
        n_groups_acc0 = st.number_input(
            "加速测量组数", min_value=1, max_value=10, value=3, key="acc0_groups"
        )
        
        acc0_data = []
        for i in range(n_groups_acc0):
            st.markdown(f"**第 {i+1} 组**")
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                N_acc0 = st.number_input(
                    f"圈数 N", min_value=1.0, value=3.0, step=0.5, key=f"N_acc0_{i}"
                )
            with sub_col2:
                t_acc0 = st.number_input(
                    f"时间 t (s)", min_value=0.001, value=3.0, step=0.01, key=f"t_acc0_{i}"
                )
            acc0_data.append((N_acc0, t_acc0))
        
        if st.button("计算空载加速角加速度", key="calc_acc0"):
            alphas_acc0 = []
            for N, t in acc0_data:
                a = calculate_alpha(N, t)
                alphas_acc0.append(a)
            
            alpha_acc0_avg = np.mean(alphas_acc0)
            alpha_acc0_std = np.std(alphas_acc0, ddof=1) if len(alphas_acc0) > 1 else 0
            
            st.session_state['alpha_acc0_avg'] = alpha_acc0_avg
            st.session_state['alpha_acc0_std'] = alpha_acc0_std
            
            st.success(f"α_acc0 = {alpha_acc0_avg:.4f} ± {alpha_acc0_std:.4f} rad/s²")
    
    # 计算 J0 按钮
    st.markdown("---")
    if st.button("🧮 计算空载转动惯量 J₀", type="primary"):
        if 'alpha_dec_avg' in st.session_state and 'alpha_acc0_avg' in st.session_state:
            alpha_dec = st.session_state['alpha_dec_avg']
            alpha_acc0 = st.session_state['alpha_acc0_avg']
            
            # 计算 J0
            T0 = m_mass * (g - r_radius * alpha_acc0)
            # 先用近似，再迭代
            J0_approx = (m_mass * g * r_radius**2) / (alpha_acc0 + alpha_dec)
            M_mu_approx = J0_approx * alpha_dec
            
            # 精确计算
            J0 = (T0 * r_radius - M_mu_approx) / alpha_acc0
            M_mu = J0 * alpha_dec
            
            st.session_state['J0'] = J0
            st.session_state['M_mu'] = M_mu
            
            st.success("空载测量完成！")
            st.metric("空载转动惯量 J₀", f"{J0:.6f} kg·m²")
            st.metric("摩擦力矩 M_μ", f"{M_mu:.6f} N·m")
            
            # 显示详细结果
            with st.expander("查看详细计算过程"):
                st.write(f"减速角加速度 α_dec = {alpha_dec:.6f} rad/s²")
                st.write(f"加速角加速度 α_acc0 = {alpha_acc0:.6f} rad/s²")
                st.write(f"绳子拉力 T = {T0:.6f} N")
                st.write(f"J0 = ({T0:.6f} × {r_radius:.3f} - {M_mu_approx:.6f}) / {alpha_acc0:.6f}")
                st.write(f"J0 = {J0:.6f} kg·m²")
        else:
            st.warning("请先完成减速和加速角加速度的计算")

# ==================== 选项卡2：物体测量 ====================
with tab2:
    st.header("测量待测物体转动惯量")
    st.markdown("*将待测物体放置在载物盘上*")
    
    n_groups_obj = st.number_input(
        "加速测量组数", min_value=1, max_value=10, value=3, key="obj_groups"
    )
    
    obj_data = []
    for i in range(n_groups_obj):
        st.markdown(f"**第 {i+1} 组**")
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            N_obj = st.number_input(
                f"圈数 N", min_value=1.0, value=3.0, step=0.5, key=f"N_obj_{i}"
            )
        with sub_col2:
            t_obj = st.number_input(
                f"时间 t (s)", min_value=0.001, value=4.0, step=0.01, key=f"t_obj_{i}"
            )
        obj_data.append((N_obj, t_obj))
    
    if st.button("🧮 计算物体转动惯量", type="primary"):
        if 'J0' not in st.session_state:
            st.error("请先在「步骤一」中完成空载测量！")
        else:
            alphas_obj = []
            for N, t in obj_data:
                a = calculate_alpha(N, t)
                alphas_obj.append(a)
            
            alpha_obj_avg = np.mean(alphas_obj)
            alpha_obj_std = np.std(alphas_obj, ddof=1) if len(alphas_obj) > 1 else 0
            
            st.session_state['alpha_obj_avg'] = alpha_obj_avg
            st.session_state['alpha_obj_std'] = alpha_obj_std
            
            # 计算总转动惯量
            M_mu = st.session_state['M_mu']
            J_total = calculate_J(m_mass, r_radius, alpha_obj_avg, M_mu)
            J_object = J_total - st.session_state['J0']
            
            st.session_state['J_total'] = J_total
            st.session_state['J_object'] = J_object
            
            st.success("测量完成！")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("总转动惯量 J_total", f"{J_total:.6f} kg·m²")
            with col2:
                st.metric("待测物体 J_object", f"{J_object:.6f} kg·m²")
            with col3:
                st.metric("角加速度 α", f"{alpha_obj_avg:.4f} rad/s²")
    
    # 误差分析
    st.markdown("---")
    st.subheader("误差分析（与理论值对比）")
    
    compare_enabled = st.checkbox("启用理论值对比")
    
    if compare_enabled:
        col1, col2 = st.columns(2)
        with col1:
            shape = st.selectbox("形状", ["圆盘", "圆环", "圆柱"])
            mass_obj = st.number_input("待测物体质量 (kg)", min_value=0.001, value=0.500, step=0.001, format="%.3f")
        
        with col2:
            if shape == '圆盘':
                R = st.number_input("半径 R (m)", min_value=0.001, value=0.100, step=0.001, format="%.3f")
                J_theory = calculate_theoretical(mass_obj, shape, R)
            elif shape == '圆环':
                R_in = st.number_input("内径 (m)", min_value=0.001, value=0.040, step=0.001, format="%.3f")
                R_out = st.number_input("外径 (m)", min_value=0.002, value=0.060, step=0.001, format="%.3f")
                J_theory = calculate_theoretical(mass_obj, shape, R_in, R_out)
            else:  # 圆柱
                R = st.number_input("半径 R (m)", min_value=0.001, value=0.015, step=0.001, format="%.3f")
                J_theory = calculate_theoretical(mass_obj, shape, R)
        
        if st.button("📊 计算误差"):
            if 'J_object' in st.session_state:
                J_obj = st.session_state['J_object']
                relative_error = abs(J_obj - J_theory) / J_theory * 100
                
                st.markdown("---")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("理论值", f"{J_theory:.6f} kg·m²")
                with col2:
                    st.metric("实验值", f"{J_obj:.6f} kg·m²")
                with col3:
                    st.metric("相对误差", f"{relative_error:.2f}%",
                              delta=None if relative_error < 5 else f"{relative_error:.2f}%")
                
                if relative_error < 5:
                    st.success("实验结果良好，相对误差在 5% 以内！")
                elif relative_error < 10:
                    st.warning("实验结果可接受，但误差偏大，建议检查实验操作。")
                else:
                    st.error("误差较大，请检查实验装置是否水平、数据测量是否准确。")
            else:
                st.warning("请先完成物体转动惯量的测量")

# ==================== 选项卡3：平行轴定理验证 ====================
with tab3:
    st.header("平行轴定理验证")
    st.markdown("*对称放置两个相同圆柱体，改变距离 d，测量 J_total 与 d² 的关系*")
    st.latex(r"J_{total} = J_c + 2M_{cyl} \cdot d^2")
    
    # 圆柱参数
    col1, col2 = st.columns(2)
    with col1:
        m_cyl = st.number_input("单个圆柱质量 (kg)", min_value=0.001, value=0.100, step=0.001, format="%.3f")
    with col2:
        R_cyl = st.number_input("圆柱半径 (m)", min_value=0.001, value=0.015, step=0.001, format="%.3f")
    
    J_cyl_self = 0.5 * m_cyl * R_cyl**2
    st.info(f"单个圆柱自身绕质心轴转动惯量：J_cyl = {J_cyl_self:.6f} kg·m²")
    
    # 动态输入多组数据
    st.markdown("---")
    n_parallel = st.number_input("不同距离 d 的测量组数", min_value=2, max_value=10, value=4)
    
    parallel_data = []
    for i in range(n_parallel):
        st.markdown(f"**第 {i+1} 组**")
        col1, col2, col3 = st.columns(3)
        with col1:
            d = st.number_input(
                f"距离 d (m)", min_value=0.010, value=0.040 + i*0.015, step=0.001, format="%.3f",
                key=f"d_{i}"
            )
        with col2:
            N_par = st.number_input(
                f"圈数 N", min_value=1.0, value=3.0, step=0.5, key=f"N_par_{i}"
            )
        with col3:
            t_par = st.number_input(
                f"时间 t (s)", min_value=0.001, value=5.0 + i*0.3, step=0.01, key=f"t_par_{i}"
            )
        parallel_data.append((d, N_par, t_par))
    
    if st.button("📈 进行平行轴定理验证", type="primary"):
        if 'M_mu' not in st.session_state:
            st.error("请先在「步骤一」中完成空载测量！")
        else:
            M_mu = st.session_state['M_mu']
            d_squared_list = []
            J_total_list = []
            
            for d, N, t in parallel_data:
                alpha = calculate_alpha(N, t)
                J = calculate_J(m_mass, r_radius, alpha, M_mu)
                d_squared_list.append(d**2)
                J_total_list.append(J)
            
            # 线性拟合
            k, b, r2, std_k, std_b = linear_fit(d_squared_list, J_total_list)
            
            # 理论值
            k_theory = 2 * m_cyl
            J_c_theory = st.session_state.get('J0', 0) + 2 * J_cyl_self
            
            # 显示拟合结果
            st.markdown("---")
            st.subheader("拟合结果")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("斜率 k_exp", f"{k:.6f}", delta=f"vs {k_theory:.4f}")
            with col2:
                st.metric("截距 b_exp", f"{b:.6f}", delta=f"vs {J_c_theory:.4f}")
            with col3:
                st.metric("R²", f"{r2:.4f}")
            with col4:
                k_error = abs(k - k_theory) / k_theory * 100
                st.metric("斜率误差", f"{k_error:.2f}%")
            
            # 绘图
            st.markdown("---")
            st.subheader("J_total 与 d² 关系图")
            
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # 实验数据点
            ax.scatter(d_squared_list, J_total_list, color='red', marker='o',
                      s=80, label='实验数据', zorder=5)
            
            # 拟合直线
            d2_min = min(d_squared_list)
            d2_max = max(d_squared_list)
            d2_fit = np.linspace(d2_min * 0.9, d2_max * 1.1, 100)
            J_fit = k * d2_fit + b
            ax.plot(d2_fit, J_fit, 'b-', linewidth=2,
                   label=f'拟合：J = {k:.4f}d² + {b:.4f}')
            
            # 理论直线
            J_theory_line = k_theory * d2_fit + J_c_theory
            ax.plot(d2_fit, J_theory_line, 'g--', linewidth=1.5,
                   label=f'理论：J = {k_theory:.4f}d² + {J_c_theory:.4f}')
            
            ax.set_xlabel('d² (m²)', fontsize=12)
            ax.set_ylabel('J_total (kg·m²)', fontsize=12)
            ax.set_title('平行轴定理验证', fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            
            # 保存拟合结果
            st.session_state['parallel_result'] = {
                'd_squared': d_squared_list,
                'J_total': J_total_list,
                'k': k, 'b': b, 'r2': r2,
                'k_theory': k_theory, 'b_theory': J_c_theory
            }
            
            # 显示数据表
            with st.expander("查看详细数据表"):
                import pandas as pd
                df = pd.DataFrame({
                    'd (m)': [d for d, _, _ in parallel_data],
                    'd² (m²)': [f"{x:.6f}" for x in d_squared_list],
                    'α (rad/s²)': [calculate_alpha(N, t) for _, N, t in parallel_data],
                    'J_total (kg·m²)': [f"{x:.6f}" for x in J_total_list]
                })
                st.dataframe(df)

# ==================== 数据保存功能 ====================
def save_experiment_data():
    """保存所有实验数据到字典"""
    data = {
        'date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'params': {
            'm_mass': m_mass,
            'r_radius': r_radius
        },
        'empty_load': {
            'J0': st.session_state.get('J0'),
            'M_mu': st.session_state.get('M_mu'),
            'alpha_dec_avg': st.session_state.get('alpha_dec_avg'),
            'alpha_acc0_avg': st.session_state.get('alpha_acc0_avg')
        },
        'object_measurement': {
            'J_total': st.session_state.get('J_total'),
            'J_object': st.session_state.get('J_object'),
            'alpha_obj_avg': st.session_state.get('alpha_obj_avg')
        },
        'parallel_axis': st.session_state.get('parallel_result')
    }
    return data

# 处理保存请求
if st.session_state.get('save_requested'):
    data = save_experiment_data()
    json_str = json.dumps(data, indent=2, ensure_ascii=False)
    st.sidebar.download_button(
        label="📥 点击下载实验数据",
        data=json_str,
        file_name=f"inertia_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json"
    )
    st.session_state['save_requested'] = False

# 加载历史数据
if 'loaded_data' in st.session_state:
    data = st.session_state['loaded_data']
    with st.sidebar.expander("查看加载的数据"):
        st.json(data)
    if st.sidebar.button("清除加载的数据"):
        del st.session_state['loaded_data']
        st.rerun()

# ==================== 页脚 ====================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "刚体转动惯量测量系统 v3.0 | 大学物理实验 | Powered by Streamlit"
    "</div>",
    unsafe_allow_html=True
)
