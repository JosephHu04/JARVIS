from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".ppt_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ASSET_DIR = ROOT / "artifacts" / "ppt_assets"
OUTPUT_PPT = ROOT / "artifacts" / "FR5_玻璃杯抓取强化学习汇报.pptx"
OUTPUT_NOTES = ROOT / "artifacts" / "FR5_玻璃杯抓取强化学习汇报_讲稿提纲.md"

PICK_RUNS = {
    "0426-201322": "严格 pick v1",
    "0426-203358": "严格 pick 稳定化",
}
PLACE_RUNS = {
    "0426-163809": "pick_place 初版迁移",
    "0426-174222": "pick_place 课程版",
}


def ensure_dirs() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)


def set_font(run, size: int, bold: bool = False, color: RGBColor | None = None, name: str = "Microsoft YaHei"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_textbox(slide, left, top, width, height, text, size=20, color=RGBColor(25, 36, 52), bold=False, name="Microsoft YaHei", align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = align
    for idx, line in enumerate(text.split("\n")):
        if idx > 0:
            p = tf.add_paragraph()
            p.alignment = align
        run = p.add_run()
        run.text = line
        set_font(run, size=size, bold=bold, color=color, name=name)
    return box


def add_bullets(slide, left, top, width, height, items, size=20, color=RGBColor(25, 36, 52)):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.clear()
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"• {item}"
        p.level = 0
        p.space_after = Pt(8)
        for run in p.runs:
            set_font(run, size=size, color=color)
    return box


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    add_textbox(slide, Inches(0.65), Inches(0.35), Inches(10.8), Inches(0.7), title, size=26, bold=True, color=RGBColor(17, 64, 102))
    if subtitle:
        add_textbox(slide, Inches(0.67), Inches(0.95), Inches(10), Inches(0.35), subtitle, size=11, color=RGBColor(88, 104, 126))


def paint_bg(slide, color=(245, 249, 252)) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(*color)
    ribbon = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
    ribbon.fill.solid()
    ribbon.fill.fore_color.rgb = RGBColor(136, 197, 216)
    ribbon.line.fill.background()


def read_progress(run_id: str) -> pd.DataFrame:
    path = ROOT / "logs" / "PPO" / run_id / "progress.csv"
    df = pd.read_csv(path)
    reward_cols = [c for c in df.columns if c.startswith("reward/env_")]
    pose_cols = [c for c in df.columns if c.startswith("pose_reward/env_")]
    dist_cols = [c for c in df.columns if c.startswith("distance_reward/env_")]
    success_cols = [c for c in df.columns if c.startswith("success_rate/env_")]
    df["mean_reward"] = df[reward_cols].mean(axis=1, skipna=True)
    df["mean_pose_reward"] = df[pose_cols].mean(axis=1, skipna=True)
    df["mean_distance_reward"] = df[dist_cols].mean(axis=1, skipna=True)
    df["mean_success_rate"] = df[success_cols].mean(axis=1, skipna=True)
    df["step_idx"] = range(1, len(df) + 1)
    return df


def make_reward_curve(run_map: dict[str, str], out_name: str, title: str) -> Path:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=180)
    colors = ["#2f7ed8", "#22a06b", "#f28e2b", "#d1495b"]
    for idx, (run_id, label) in enumerate(run_map.items()):
        df = read_progress(run_id)
        smooth = df["mean_reward"].rolling(window=5, min_periods=1).mean()
        ax.plot(df["step_idx"], smooth, linewidth=2.2, color=colors[idx % len(colors)], label=label)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("日志记录步")
    ax.set_ylabel("平均回报")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    out_path = ASSET_DIR / out_name
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_component_curve(run_id: str, out_name: str, title: str) -> Path:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    df = read_progress(run_id)
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=180)
    ax.plot(df["step_idx"], df["mean_reward"].rolling(5, min_periods=1).mean(), label="总回报", color="#2f7ed8", linewidth=2.2)
    ax.plot(df["step_idx"], df["mean_pose_reward"].rolling(5, min_periods=1).mean(), label="位姿/抓取项", color="#22a06b", linewidth=1.8)
    ax.plot(df["step_idx"], df["mean_distance_reward"].rolling(5, min_periods=1).mean(), label="距离/搬运项", color="#f28e2b", linewidth=1.8)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("日志记录步")
    ax.set_ylabel("奖励")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    out_path = ASSET_DIR / out_name
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def extract_frames(gif_path: Path, prefix: str) -> list[Path]:
    img = Image.open(gif_path)
    total = getattr(img, "n_frames", 1)
    picks = sorted({0, max(0, total // 2), max(0, total - 1)})
    out_paths = []
    for idx, frame_id in enumerate(picks, start=1):
        img.seek(frame_id)
        frame = img.convert("RGB")
        out_path = ASSET_DIR / f"{prefix}_{idx}.png"
        frame.save(out_path)
        out_paths.append(out_path)
    return out_paths


def run_summary(run_id: str) -> dict[str, float]:
    df = read_progress(run_id)
    return {
        "max_reward": float(df["mean_reward"].max(skipna=True)),
        "last_reward": float(df["mean_reward"].dropna().iloc[-1]),
        "max_success": float(df["mean_success_rate"].max(skipna=True)),
        "rows": float(len(df)),
    }


def add_image(slide, path: Path, left, top, width=None, height=None):
    if width is not None and height is not None:
        return slide.shapes.add_picture(str(path), left, top, width=width, height=height)
    if width is not None:
        return slide.shapes.add_picture(str(path), left, top, width=width)
    if height is not None:
        return slide.shapes.add_picture(str(path), left, top, height=height)
    return slide.shapes.add_picture(str(path), left, top)


def add_code_block(slide, left, top, width, height, title, code):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(29, 39, 54)
    shape.line.color.rgb = RGBColor(29, 39, 54)
    add_textbox(slide, left + Inches(0.15), top + Inches(0.08), width - Inches(0.3), Inches(0.25), title, size=12, bold=True, color=RGBColor(150, 218, 255))
    add_textbox(
        slide,
        left + Inches(0.15),
        top + Inches(0.35),
        width - Inches(0.3),
        height - Inches(0.45),
        code,
        size=11,
        color=RGBColor(234, 240, 247),
        name="Consolas",
    )


def build_presentation() -> None:
    ensure_dirs()

    pick_curve = make_reward_curve(PICK_RUNS, "pick_reward_curve.png", "阶段一: 严格 pick 训练回报走势")
    place_curve = make_reward_curve(PLACE_RUNS, "place_reward_curve.png", "阶段二: pick_place 迁移训练回报走势")
    place_component = make_component_curve("174222".replace("174222", "0426-174222"), "place_component_curve.png", "课程版 pick_place 奖励组成")
    pick_frames = extract_frames(ROOT / "artifacts" / "true_pick_stabilized_demo.gif", "pick_demo")
    place_frames = extract_frames(ROOT / "artifacts" / "pick_place_hover_demo.gif", "place_demo")

    pick_v1 = run_summary("0426-201322")
    pick_v2 = run_summary("0426-203358")
    place_v2 = run_summary("0426-174222")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide, (243, 248, 251))
    glass = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.15), Inches(12.1), Inches(5.55))
    glass.fill.solid()
    glass.fill.fore_color.rgb = RGBColor(255, 255, 255)
    glass.fill.transparency = 0.06
    glass.line.color.rgb = RGBColor(210, 226, 236)
    add_textbox(slide, Inches(0.95), Inches(1.35), Inches(8.7), Inches(0.8), "FR5 玻璃杯抓取强化学习汇报", size=28, bold=True, color=RGBColor(18, 67, 107))
    add_textbox(slide, Inches(0.98), Inches(2.15), Inches(7.7), Inches(1.4),
                "主题: 针对透明玻璃杯导致视觉抓取成功率下降的问题，\n通过 PyBullet 场景改造 + 分阶段强化学习训练，提高抓起与搬运能力。",
                size=18, color=RGBColor(54, 74, 95))
    add_bullets(slide, Inches(1.0), Inches(3.55), Inches(5.5), Inches(1.8), [
        "小组整体从 3 个方向改进，我负责强化学习部分。",
        "本 PPT 重点展示训练数据、关键代码改动、当前效果与剩余问题。",
    ], size=17)
    add_image(slide, pick_frames[-1], Inches(8.2), Inches(1.55), width=Inches(3.8))

    # Slide 2
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "1. 项目背景与分工", "为什么普通视觉抓取在玻璃杯场景下容易退化")
    add_bullets(slide, Inches(0.8), Inches(1.45), Inches(5.9), Inches(4.7), [
        "玻璃杯存在透明、反光、边缘不明显等特性，传统视觉抓取策略容易出现定位误差和夹持不稳。",
        "我们的小组目标不是只让机械臂“碰到杯子”，而是让它能够真正抓起，再搬运到固定位置。",
        "小组从 3 个方向并行推进: 感知/视觉改进、末端执行与结构策略改进、强化学习控制策略改进。",
        "我负责的是强化学习部分: 复现原仓库、重建玻璃杯场景、设计奖励、训练 pick 与 pick_place 两阶段策略。",
    ], size=18)
    timeline = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(7.0), Inches(1.55), Inches(5.5), Inches(4.8))
    timeline.fill.solid()
    timeline.fill.fore_color.rgb = RGBColor(232, 244, 248)
    timeline.line.color.rgb = RGBColor(196, 220, 230)
    add_textbox(slide, Inches(7.35), Inches(1.8), Inches(4.8), Inches(0.35), "强化学习工作主线", size=18, bold=True, color=RGBColor(18, 67, 107))
    add_bullets(slide, Inches(7.35), Inches(2.3), Inches(4.6), Inches(3.5), [
        "先复现原始 FR5 抓取仓库，并修复路径、依赖和脚本入口问题。",
        "把目标物改成“玻璃杯”外观，杯子初始位置随机化，放到桌面真实抓取场景。",
        "把单一抓取任务拆成两个阶段: pick 和 pick_place。",
        "识别出“推着走也算成功”的漏洞后，重写抓取判定与奖励函数。",
    ], size=17)

    # Slide 3
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "2. 仿真环境改造", "从原始目标体到玻璃杯场景")
    add_bullets(slide, Inches(0.8), Inches(1.35), Inches(4.3), Inches(4.8), [
        "目标物视觉模型换成半透明杯体，颜色和高光更接近玻璃材质。",
        "杯子不再固定在支撑台上，而是直接放在桌面上，增加真实抓取难度。",
        "每次 reset 都对杯子的初始位置做随机采样，避免策略只记住单一位置。",
        "在放置任务中增加固定投放区和悬停中间点，降低直接放置的学习难度。",
    ], size=18)
    add_image(slide, pick_frames[0], Inches(5.3), Inches(1.5), width=Inches(2.25))
    add_image(slide, pick_frames[1], Inches(7.8), Inches(1.5), width=Inches(2.25))
    add_image(slide, pick_frames[2], Inches(10.3), Inches(1.5), width=Inches(2.25))
    add_image(slide, place_frames[-1], Inches(6.7), Inches(4.25), width=Inches(4.0))
    add_textbox(slide, Inches(5.45), Inches(3.9), Inches(6.5), Inches(0.25),
                "左到右: 接近杯子 -> 双指接触并抬升 -> 稳定化后的抓起效果", size=12, color=RGBColor(88, 104, 126))
    add_textbox(slide, Inches(6.8), Inches(6.2), Inches(4.2), Inches(0.5),
                "右下图展示放置任务中的绿色目标区域。", size=13, color=RGBColor(88, 104, 126))

    # Slide 4
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "3. 关键代码一: 训练入口与任务拆分")
    add_bullets(slide, Inches(0.8), Inches(1.35), Inches(4.35), Inches(4.9), [
        "训练脚本新增 `--task` 参数，把任务显式拆成 `grasp`、`pick`、`pick_place`。",
        "新增 `--load_model_path`，可以让第二阶段直接从第一阶段的 pick 模型继续微调。",
        "训练时用 `SubprocVecEnv` 并行多个环境，加快样本收集速度。",
        "这样做的意义是先把“抓起来”学稳，再去学“搬到固定点并释放”。",
    ], size=18)
    add_code_block(
        slide,
        Inches(5.45),
        Inches(1.35),
        Inches(3.2),
        Inches(3.0),
        "utils/arguments.py",
        "parser.add_argument('--task', choices=['grasp', 'pick', 'pick_place'])\n"
        "parser.add_argument('--load_model_path', type=str, default='')",
    )
    add_code_block(
        slide,
        Inches(8.85),
        Inches(1.35),
        Inches(3.6),
        Inches(3.0),
        "FR_Gym/Fr5_train.py",
        "if args.task in ('pick', 'pick_place'):\n"
        "    env = FR5PickPlaceEnv(gui=..., task_mode=args.task)\n"
        "...\n"
        "env = SubprocVecEnv([make_env(i) for i in range(num_train)])\n"
        "if args.load_model_path:\n"
        "    model = PPO.load(args.load_model_path, env=env)",
    )
    add_textbox(slide, Inches(5.45), Inches(4.75), Inches(6.7), Inches(1.3),
                "解释时可以直接说: 我们把原来的单任务训练改成了“分阶段课程学习”。\n第一阶段只优化抓起，第二阶段在抓起模型基础上继续学搬运和放置。",
                size=16, color=RGBColor(54, 74, 95))

    # Slide 5
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "4. 关键代码二: 环境状态、动作与真抓取判定")
    add_bullets(slide, Inches(0.8), Inches(1.35), Inches(4.25), Inches(4.9), [
        "动作空间从关节角度直接控制，改成末端笛卡尔增量控制: `dx, dy, dz, gripper_delta`。",
        "环境内部通过逆运动学把末端目标位置转成关节控制，减轻策略学习难度。",
        "只有左右两根手指都和杯子形成有效接触，系统才允许进入“已抓取”状态。",
        "这一步是整个项目里很重要的纠偏: 防止把“推着杯子走”误判为抓取成功。",
    ], size=18)
    add_code_block(
        slide,
        Inches(5.25),
        Inches(1.25),
        Inches(3.35),
        Inches(3.2),
        "FR_Gym/Fr5_pick_place_env.py",
        "low_action = np.array([-1.0] * 4)\n"
        "high_action = np.array([1.0] * 4)\n"
        "self.action_space = spaces.Box(low=low_action, high=high_action)\n"
        "...\n"
        "self.ee_target_center += action[:3] * self.ee_step\n"
        "ik_result = self.p.calculateInverseKinematics(self.fr5, 6, wrist_target)",
    )
    add_code_block(
        slide,
        Inches(8.85),
        Inches(1.25),
        Inches(3.4),
        Inches(3.2),
        "FR_Gym/Fr5_pick_place_env.py",
        "def _has_valid_grasp_contacts(self):\n"
        "    for contact_point in contact_points:\n"
        "        link_index = contact_point[3]\n"
        "        normal_force = contact_point[9]\n"
        "        if link_index == self.left_finger_link:\n"
        "            left_contact |= normal_force > 1.0\n"
        "        elif link_index == self.right_finger_link:\n"
        "            right_contact |= normal_force > 1.0\n"
        "    return left_contact and right_contact",
    )
    add_textbox(slide, Inches(5.35), Inches(4.8), Inches(6.7), Inches(1.3),
                "如果答辩老师问“为什么要改动作空间”，可以回答: 让策略直接学末端移动，比同时学习 6 个关节的耦合控制更稳定，样本效率也更高。",
                size=16, color=RGBColor(54, 74, 95))

    # Slide 6
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "5. 关键代码三: 奖励函数设计")
    add_bullets(slide, Inches(0.8), Inches(1.35), Inches(4.35), Inches(4.9), [
        "奖励不是只看最终成功，而是拆成接近杯子、形成接触、抬升、搬运、悬停、放置多个子项。",
        "在 pick 任务里，抓起高度奖励和双指接触奖励更重。",
        "在 pick_place 任务里，先鼓励抬升并到达悬停点，再鼓励向固定放置区移动。",
        "碰桌、掉落、过高乱抬、无效接近都会被罚分，帮助策略形成更稳定的动作习惯。",
    ], size=18)
    add_code_block(
        slide,
        Inches(5.25),
        Inches(1.25),
        Inches(6.9),
        Inches(3.7),
        "FR_Gym/reward_pick_place.py",
        "approach_reward = approach_scale * (self.last_pick_distance - pick_distance)\n"
        "lift_reward = (80.0 if is_pick_task else 45.0) * max(target_height - self.target_grasp_z, 0.0)\n"
        "if left_contact and right_contact:\n"
        "    contact_bonus += 30.0 if is_pick_task else 20.0\n"
        "...\n"
        "if is_pick_task and picked:\n"
        "    success_bonus = 1200.0\n"
        "elif placed:\n"
        "    success_bonus = 1400.0",
    )
    add_textbox(slide, Inches(5.3), Inches(5.2), Inches(6.8), Inches(1.0),
                "讲解重点: 这里用的是“分解式奖励”。因为玻璃杯抓取太难，如果只用终点奖励，训练会非常稀疏，策略几乎学不到东西。",
                size=16, color=RGBColor(54, 74, 95))

    # Slide 7
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "6. 训练数据: 阶段一 pick", "目标是先学会真正抓住并抬起玻璃杯")
    add_image(slide, pick_curve, Inches(0.8), Inches(1.45), width=Inches(7.1))
    add_textbox(slide, Inches(8.2), Inches(1.55), Inches(3.9), Inches(0.4), "日志摘要", size=18, bold=True, color=RGBColor(18, 67, 107))
    add_bullets(slide, Inches(8.15), Inches(2.0), Inches(4.2), Inches(3.5), [
        f"0426-201322: 平均回报峰值约 {pick_v1['max_reward']:.1f}，是严格真抓取判定后的第一版可用模型。",
        f"0426-203358: 平均回报峰值约 {pick_v2['max_reward']:.1f}，是后续稳定化版本。",
        "人工回放验证中，`0426-203358/PPO-run-eposide9.zip` 在 5 次测试里约有 3 次能完成抓起，成功率约 0.6。",
        "但当前仍存在一个问题: 抬升后有时会退化成单侧接触，说明夹持稳定性还不够。",
    ], size=17)
    add_textbox(slide, Inches(0.95), Inches(6.2), Inches(6.9), Inches(0.5),
                "结论: 第一阶段已经从“靠近杯子”推进到“部分可重复地抓起玻璃杯”。", size=15, color=RGBColor(54, 74, 95))

    # Slide 8
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "7. 训练数据: 阶段二 pick_place", "在抓起基础上继续学习搬运和固定点放置")
    add_image(slide, place_curve, Inches(0.7), Inches(1.35), width=Inches(6.0))
    add_image(slide, place_component, Inches(6.95), Inches(1.35), width=Inches(5.7))
    add_bullets(slide, Inches(0.85), Inches(5.2), Inches(12.0), Inches(1.2), [
        f"课程版 run `0426-174222` 的日志平均回报峰值约 {place_v2['max_reward']:.1f}，比初版迁移更高，说明课程设计起到了一定作用。",
        "从演示上看，策略已经能在部分回合完成抓起并朝目标区域移动，但“稳定放下且留在固定区域”仍未完全学会。",
    ], size=16)
    add_textbox(slide, Inches(0.9), Inches(6.2), Inches(12.0), Inches(0.45),
                "原因分析: 第二阶段同时要兼顾保持夹持、路径移动、到点释放，信用分配比第一阶段更难。", size=15, color=RGBColor(54, 74, 95))

    # Slide 9
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "8. 当前结果、困难与改进")
    left = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.5), Inches(3.8), Inches(4.9))
    left.fill.solid()
    left.fill.fore_color.rgb = RGBColor(231, 245, 237)
    left.line.color.rgb = RGBColor(183, 221, 196)
    mid = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(4.8), Inches(1.5), Inches(3.8), Inches(4.9))
    mid.fill.solid()
    mid.fill.fore_color.rgb = RGBColor(255, 245, 225)
    mid.line.color.rgb = RGBColor(233, 210, 165)
    right = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(8.8), Inches(1.5), Inches(3.7), Inches(4.9))
    right.fill.solid()
    right.fill.fore_color.rgb = RGBColor(244, 237, 249)
    right.line.color.rgb = RGBColor(216, 199, 230)
    add_textbox(slide, Inches(1.0), Inches(1.8), Inches(3.1), Inches(0.3), "已经做到", size=18, bold=True, color=RGBColor(17, 96, 63))
    add_bullets(slide, Inches(1.0), Inches(2.2), Inches(3.1), Inches(3.7), [
        "把原仓库完整复现到 PyBullet 并跑通。",
        "把目标换成玻璃杯，且初始位置随机化。",
        "训练出能够部分真实抓起玻璃杯的 pick 模型。",
        "建立了 pick -> pick_place 的分阶段训练框架。",
    ], size=16)
    add_textbox(slide, Inches(5.0), Inches(1.8), Inches(3.1), Inches(0.3), "遇到的困难", size=18, bold=True, color=RGBColor(153, 102, 19))
    add_bullets(slide, Inches(5.0), Inches(2.2), Inches(3.1), Inches(3.7), [
        "玻璃杯接触特性复杂，策略很容易学成推、蹭、顶。",
        "奖励过于稀疏时几乎学不到抓取动作。",
        "放置任务的信用分配更长，训练更不稳定。",
        "仿真里看起来像抓住，不代表真的是稳定夹持。",
    ], size=16)
    add_textbox(slide, Inches(9.0), Inches(1.8), Inches(3.0), Inches(0.3), "我们怎么改", size=18, bold=True, color=RGBColor(94, 49, 132))
    add_bullets(slide, Inches(9.0), Inches(2.2), Inches(3.0), Inches(3.7), [
        "改动作空间，用末端增量控制。",
        "改奖励，加入接近、接触、抬升、搬运、放置子项。",
        "改判定，要求双指有效接触后才允许附着。",
        "改训练流程，先学抓起，再学放置。",
    ], size=16)

    # Slide 10
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    paint_bg(slide)
    add_title(slide, "9. 下一步计划与答辩可用结论")
    add_bullets(slide, Inches(0.8), Inches(1.45), Inches(5.9), Inches(4.8), [
        "下一步会先继续提升第一阶段抓取稳定性，尤其是要求抬升后持续保持双侧接触。",
        "尝试进一步减弱约束附着对结果的帮助，让抓取更接近纯物理夹持。",
        "继续优化杯子碰撞体、摩擦参数和手指接触几何，减少“单侧挂住”的情况。",
        "等第一阶段稳定后，再把第二阶段的放置策略重新细化。",
    ], size=18)
    quote = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(7.15), Inches(1.7), Inches(5.1), Inches(3.7))
    quote.fill.solid()
    quote.fill.fore_color.rgb = RGBColor(228, 241, 248)
    quote.line.color.rgb = RGBColor(190, 214, 226)
    add_textbox(slide, Inches(7.45), Inches(2.0), Inches(4.5), Inches(0.4), "答辩时可以直接说的结论", size=18, bold=True, color=RGBColor(18, 67, 107))
    add_textbox(slide, Inches(7.45), Inches(2.55), Inches(4.35), Inches(2.2),
                "我们已经完成了玻璃杯场景下强化学习训练框架的重建，\n并且把早期“伪成功”的问题识别出来并修正。\n目前第一阶段已经能够在部分回合中真实抓起玻璃杯，\n第二阶段已经具备搬运趋势，但稳定放置还在继续优化。",
                size=18, color=RGBColor(39, 55, 74))
    add_textbox(slide, Inches(7.45), Inches(5.1), Inches(4.0), Inches(0.4), "这句话既真实，也能体现你做的工作量。", size=14, color=RGBColor(88, 104, 126))

    prs.save(str(OUTPUT_PPT))

    notes = """# FR5 玻璃杯抓取强化学习汇报提纲

## 第 1 页
我负责的是强化学习部分，主要任务是把原始仓库复现到 PyBullet，再把目标从普通物体改成玻璃杯，最后训练机械臂完成抓起和放置。

## 第 2 页
这里先交代项目背景。玻璃杯会带来透明、反光、轮廓不稳定的问题，所以普通视觉机器人在这个场景下成功率会下降。我们小组从三个方向改进，我负责强化学习控制策略。

## 第 3 页
这一页强调场景改造。不是只换了一个模型，而是把杯子直接放到桌面上，并且每次随机初始化位置，让策略必须学会泛化。

## 第 4 页
这里讲分阶段训练。先把抓取学会，再把放置学会。因为如果一开始就让策略同时学抓、学搬、学放，任务太复杂，很难收敛。

## 第 5 页
这里讲动作空间和抓取判定。我把控制方式改成末端增量控制，并加入双指有效接触判定，这是为了防止“推着杯子走”也被算成成功。

## 第 6 页
这里讲奖励函数。奖励被拆成接近、接触、抬升、搬运、放置几个部分，这样可以缓解稀疏奖励问题。

## 第 7 页
这里展示第一阶段结果。现在已经可以在部分回合里完成真实抓起，但稳定性还不够，尤其是抬起来后有时会变成单侧接触。

## 第 8 页
这里展示第二阶段结果。目前能看到抓起后向目标区域移动的趋势，但稳定放置还没有完全成功。

## 第 9 页
这一页要诚实。我们确实做出了阶段性结果，但也明确指出问题还在，比如夹持稳定性和放置成功率。

## 第 10 页
最后强调结论: 我们不是只跑通了一个 demo，而是搭建了一整套玻璃杯抓取强化学习训练流程，并且已经验证第一阶段是有效的。
"""
    OUTPUT_NOTES.write_text(notes, encoding="utf-8")


if __name__ == "__main__":
    build_presentation()
