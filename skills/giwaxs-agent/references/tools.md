# 工具函数 API 参考

所有工具从 `giwaxs_agent.tools` 导入。

---

## io_tools.py — 核心 IO 与分析工具

### read_detector_image
```python
def read_detector_image(path: str) -> dict:
    """读取探测器图像。返回 {data: ndarray, header: dict, shape: tuple, format: str}"""
```

### load_calibration
```python
def load_calibration(poni_path: str, *, expected_sha256: str | None = None) -> dict:
    """检查几何和文件摘要。返回 ai、波长（Å 或 None）、geometry_params、poni_sha256 等。"""
```

### save_calibration
```python
def save_calibration(ai, path: str, *, diagnostic: bool = False) -> str:
    """在新路径导出 .poni，读回核对几何。目标存在时抛出 FileExistsError。"""
```

### integrate_giwaxs_2d
```python
def integrate_giwaxs_2d(data: ndarray, ai, incident_angle: float,
                         npt_qip: int = 500, npt_qoop: int = 500) -> dict:
    """GIWAXS 2D 积分。返回 {q_ip, q_oop, intensity (2D), mask}"""
```

### integrate_1d_profile
```python
def integrate_1d_profile(data: ndarray, ai, npt: int = 1000) -> dict:
    """全环 1D 积分。返回 {q: ndarray, I: ndarray, sigma: ndarray}"""
```

### subtract_background_snip
```python
def subtract_background_snip(intensity: ndarray) -> ndarray:
    """silx SNIP 背景扣除。"""
```

### detect_peaks_1d
```python
def detect_peaks_1d(q: ndarray, intensity: ndarray, prominence: float = 3.0,
                    width: float = 3.0, min_snr: float = 2.0) -> list[dict]:
    """SciPy 峰检测。fwhm_q 是按实际 q 网格插值的半突出度宽度。"""
```

### fit_peak_profile
```python
def fit_peak_profile(q: ndarray, intensity: ndarray, q_center: float, window: float = 0.05) -> dict:
    """先检查 success。成功时返回 q、fwhm、eta、窗口内积分 area 和中心标准误 q_err。
    失败时返回 reason 和输入中心，宽度、混合比例、积分与标准误为 None。
    """
```

### match_phases_database
```python
def match_phases_database(d_spacings: list[float], intensities: list[float],
                           db_path: str) -> list[dict]:
    """与钙钛矿相数据库匹配。返回 [{name, matching_score, matched_peak_indices, confidence}]"""
```

### compute_hermans_factor
```python
def compute_hermans_factor(chi: ndarray, I: ndarray) -> dict:
    """计算 Herman 取向因子。返回 {hermans_f, classification}"""
```

### extract_tube_cut
```python
def extract_tube_cut(q_ip: ndarray, q_oop: ndarray, intensity_2d: ndarray,
                      q_center: float, delta_q: float = 0.03) -> dict:
    """提取方位角管切割。返回 {chi, I_raw, I_subtracted}"""
```

### estimate_snr
```python
def estimate_snr(data: ndarray) -> float:
    """估算信噪比。"""
```

### check_beam_damage
```python
def check_beam_damage(frame_intensities: list[float], pbI2_q_region: list[float] | None = None) -> dict:
    """检查时间序列的强度趋势。单帧报告将束流损伤标为未评估。"""
```

### compute_d_spacings
```python
def compute_d_spacings(q_values: list[float]) -> list[float]:
    """q → d-spacing 转换。d = 2π/q。"""
```

### apply_corrections
```python
def apply_corrections(data: ndarray, ai) -> ndarray:
    """应用探测器修正 (暗场、平场、极化因子等)。"""
```

---

## chi_parser.py — .chi 文件解析

### parse_chi_file
```python
def parse_chi_file(path: str) -> dict:
    """解析 .chi 积分文件。返回 {two_theta: ndarray, intensity: ndarray, x_label: str, ...}"""
```

### convert_2theta_to_q
```python
def convert_2theta_to_q(two_theta: ndarray, wavelength: float) -> ndarray:
    """2θ → q 转换。q = 4π sin(θ) / λ。"""
```

### detect_peaks_in_chi
```python
def detect_peaks_in_chi(two_theta: ndarray, intensity: ndarray, wavelength: float,
                         prominence: float = 3.0, min_snr: float = 1.5) -> list[dict]:
    """在 .chi 数据中检测地面真值峰。返回 [{q_total, intensity, confidence}]"""
```

### estimate_wavelength_from_perovskite
```python
def estimate_wavelength_from_perovskite(two_theta: ndarray, intensity: ndarray) -> float | None:
    """从钙钛矿 (100) 峰位估算波长。"""
```

### match_peaks
```python
def match_peaks(pipeline_peaks: list[dict], chi_peaks: list[dict],
                tolerance_q: float = 0.03) -> dict:
    """匹配管线峰与地面真值峰。返回 {n_matched, precision, recall, f1, mean_delta_q}"""
```

### compute_curve_correlation
```python
def compute_curve_correlation(q1, I1, q2, I2) -> float:
    """计算两条 I(q) 曲线的相关系数。"""
```

---

## peak_filters.py — 三规则投票过滤

### BraggFilter
```python
class BraggFilter:
    """Bragg 峰数据库过滤器。从 perovskite_phases.yaml 加载。"""
    def __init__(self, phases_path: str)
    # reflections: list of (hkl, q, d, intensity)
```

### three_rule_vote
```python
def three_rule_vote(peaks: list[dict], q: ndarray, I: ndarray, noise_std: float,
                    bragg_filter: BraggFilter, **kwargs) -> list[dict]:
    """三规则投票过滤峰 (Complex & Intelligent Systems 2024):
    Rule 1: SNR > min_snr
    Rule 2: Peak shape asymmetry check
    Rule 3: Match against Bragg database
    Need ≥2 of 3 to accept.
    """
```

### voting_summary
```python
def voting_summary(filtered_peaks: list[dict]) -> dict:
    """三规则投票摘要统计。"""
```

---

## vlm_client.py — VLM 客户端

### generate_vlm_report
```python
def generate_vlm_report(tool_outputs: dict, model: str = "claude-sonnet-4-5") -> str:
    """用 VLM 生成分析报告。输入工具输出，返回自然语言摘要。"""
```

### generate_rule_based_report
```python
def generate_rule_based_report(tool_outputs: dict) -> str:
    """VLM 不可用时的规则基回退报告。"""
```

---

## q_nm 坐标转换 ⚠️

.qhi 文件中标记为 `q_nm` 空间的数据：
```
Q(nm⁻¹) = 2π/d(nm) = 20π/d(Å) = 10 × 2π/d(Å) = 10 × q(Å⁻¹)
∴ q(Å⁻¹) = Q(nm⁻¹) / 10
```

**不是 /100。** 此 bug 已在 loop_v2.py 和 bayesian_tune.py 中修复。
