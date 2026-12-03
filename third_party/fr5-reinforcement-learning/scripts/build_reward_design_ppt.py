from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / ".ppt_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUTPUT_PPT = ROOT / "artifacts" / "RL_Reward_Design_English.pptx"
OUTPUT_SCRIPT = ROOT / "artifacts" / "RL_Reward_Design_Chinese_Script.md"


def set_font(run, size: int, bold: bool = False, color: tuple[int, int, int] = (34, 45, 61), name: str = "Aptos"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = name
    run.font.color.rgb = RGBColor(*color)


def bg(slide, color=(245, 248, 252)) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(*color)
    bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor(178, 34, 52)
    bar.line.fill.background()


def add_text(slide, left, top, width, height, text, size=18, bold=False, color=(34, 45, 61), align=PP_ALIGN.LEFT, font="Aptos"):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.clear()
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        set_font(run, size=size, bold=bold, color=color, name=font)
    return box


def add_bullets(slide, left, top, width, height, items, size=18, color=(34, 45, 61)):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.clear()
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"• {item}"
        p.space_after = Pt(7)
        for run in p.runs:
            set_font(run, size=size, color=color)
    return box


def title(slide, text: str, subtitle: str = "") -> None:
    add_text(slide, Inches(0.65), Inches(0.35), Inches(10.8), Inches(0.45), text, size=26, bold=True, color=(117, 15, 33))
    if subtitle:
        add_text(slide, Inches(0.67), Inches(0.83), Inches(10.6), Inches(0.28), subtitle, size=11, color=(96, 108, 124))


def box(slide, left, top, width, height, fill, line=(210, 219, 232)):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*fill)
    shape.line.color.rgb = RGBColor(*line)
    return shape


def arrow(slide, left, top, width, height, fill=(155, 169, 187)):
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RIGHT_ARROW, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor(*fill)
    shape.line.color.rgb = RGBColor(*fill)
    return shape


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    panel = box(slide, Inches(0.55), Inches(1.0), Inches(12.1), Inches(5.8), (255, 255, 255))
    add_text(slide, Inches(0.95), Inches(1.35), Inches(7.8), Inches(0.75), "Reinforcement Learning Design\nfor Glass-Cup Grasping", size=28, bold=True, color=(117, 15, 33))
    add_text(slide, Inches(0.98), Inches(2.25), Inches(7.6), Inches(1.2),
             "State, Action, Reward, and Policy Design\nin the FR5 Pick-and-Place Task", size=20, color=(48, 62, 80))
    add_bullets(slide, Inches(1.0), Inches(3.75), Inches(5.7), Inches(2.0), [
        "Task: grasp a glass cup and place it in a fixed region.",
        "Challenge: sparse reward, unstable contact, and false-success behaviors.",
        "Solution: structured observation, Cartesian action space, and staged reward shaping.",
    ], size=17)
    box(slide, Inches(8.35), Inches(1.6), Inches(3.3), Inches(1.0), (236, 243, 252))
    add_text(slide, Inches(8.6), Inches(1.9), Inches(2.8), Inches(0.3), "State -> Policy -> Action", size=18, bold=True, color=(33, 77, 128), align=PP_ALIGN.CENTER)
    box(slide, Inches(8.35), Inches(2.95), Inches(3.3), Inches(1.0), (250, 239, 232))
    add_text(slide, Inches(8.6), Inches(3.25), Inches(2.8), Inches(0.3), "Environment -> Reward", size=18, bold=True, color=(142, 74, 25), align=PP_ALIGN.CENTER)
    box(slide, Inches(8.35), Inches(4.3), Inches(3.3), Inches(1.0), (234, 245, 237))
    add_text(slide, Inches(8.6), Inches(4.6), Inches(2.8), Inches(0.3), "Policy Update by PPO", size=18, bold=True, color=(27, 111, 57), align=PP_ALIGN.CENTER)

    # 2
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "1. RL Loop in Our Task", "How the training process works at every step")
    box(slide, Inches(0.7), Inches(1.55), Inches(2.1), Inches(1.0), (230, 241, 252))
    box(slide, Inches(3.15), Inches(1.55), Inches(2.1), Inches(1.0), (249, 238, 229))
    box(slide, Inches(5.6), Inches(1.55), Inches(2.1), Inches(1.0), (235, 245, 236))
    box(slide, Inches(8.05), Inches(1.55), Inches(2.1), Inches(1.0), (243, 237, 249))
    box(slide, Inches(10.5), Inches(1.55), Inches(2.1), Inches(1.0), (246, 246, 246))
    add_text(slide, Inches(0.95), Inches(1.88), Inches(1.6), Inches(0.25), "State", size=19, bold=True, color=(33, 77, 128), align=PP_ALIGN.CENTER)
    add_text(slide, Inches(3.42), Inches(1.88), Inches(1.55), Inches(0.25), "Policy", size=19, bold=True, color=(142, 74, 25), align=PP_ALIGN.CENTER)
    add_text(slide, Inches(5.82), Inches(1.88), Inches(1.65), Inches(0.25), "Action", size=19, bold=True, color=(27, 111, 57), align=PP_ALIGN.CENTER)
    add_text(slide, Inches(8.28), Inches(1.88), Inches(1.65), Inches(0.25), "Reward", size=19, bold=True, color=(104, 48, 140), align=PP_ALIGN.CENTER)
    add_text(slide, Inches(10.72), Inches(1.88), Inches(1.65), Inches(0.25), "Update", size=19, bold=True, color=(88, 96, 105), align=PP_ALIGN.CENTER)
    arrow(slide, Inches(2.78), Inches(1.83), Inches(0.28), Inches(0.38))
    arrow(slide, Inches(5.22), Inches(1.83), Inches(0.28), Inches(0.38))
    arrow(slide, Inches(7.68), Inches(1.83), Inches(0.28), Inches(0.38))
    arrow(slide, Inches(10.12), Inches(1.83), Inches(0.28), Inches(0.38))
    add_bullets(slide, Inches(0.85), Inches(3.0), Inches(11.8), Inches(3.6), [
        "The environment provides the current observation of the robot, cup, and place target.",
        "The policy network maps this state to an action in Cartesian space.",
        "The action is executed in PyBullet through inverse kinematics and gripper control.",
        "The reward function scores whether the action moves the robot closer to grasping and placing success.",
        "PPO uses these rewards to gradually improve the policy parameters.",
    ], size=18)

    # 3
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "2. State Design", "19-dimensional structured observation for stable learning")
    add_bullets(slide, Inches(0.75), Inches(1.35), Inches(5.1), Inches(5.2), [
        "3 dims: gripper center position",
        "6 dims: joint angles",
        "3 dims: cup relative position to the gripper",
        "3 dims: place/hover target relative position to the cup",
        "1 dim: gripper opening width",
        "3 dims: task flags (attached, lifted, reached hover)",
    ], size=18)
    box(slide, Inches(6.15), Inches(1.45), Inches(6.0), Inches(4.8), (255, 255, 255))
    add_text(slide, Inches(6.45), Inches(1.75), Inches(5.4), Inches(0.3), "Why this state works", size=19, bold=True, color=(117, 15, 33))
    add_bullets(slide, Inches(6.45), Inches(2.2), Inches(5.2), Inches(3.8), [
        "It compresses the task into geometry instead of using raw images.",
        "It tells the policy where the hand is, where the cup is, and where the cup should go.",
        "It exposes task progress with explicit binary flags.",
        "This improves sample efficiency and makes training more stable than end-to-end vision at this stage.",
    ], size=17)

    # 4
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "3. Action Design", "A 4D Cartesian action is easier than direct joint control")
    box(slide, Inches(0.8), Inches(1.55), Inches(2.1), Inches(0.9), (230, 241, 252))
    add_text(slide, Inches(1.1), Inches(1.83), Inches(1.5), Inches(0.25), "dx", size=22, bold=True, color=(33, 77, 128), align=PP_ALIGN.CENTER)
    box(slide, Inches(3.2), Inches(1.55), Inches(2.1), Inches(0.9), (230, 241, 252))
    add_text(slide, Inches(3.5), Inches(1.83), Inches(1.5), Inches(0.25), "dy", size=22, bold=True, color=(33, 77, 128), align=PP_ALIGN.CENTER)
    box(slide, Inches(5.6), Inches(1.55), Inches(2.1), Inches(0.9), (230, 241, 252))
    add_text(slide, Inches(5.9), Inches(1.83), Inches(1.5), Inches(0.25), "dz", size=22, bold=True, color=(33, 77, 128), align=PP_ALIGN.CENTER)
    box(slide, Inches(8.0), Inches(1.55), Inches(3.0), Inches(0.9), (249, 238, 229))
    add_text(slide, Inches(8.3), Inches(1.83), Inches(2.4), Inches(0.25), "gripper_delta", size=22, bold=True, color=(142, 74, 25), align=PP_ALIGN.CENTER)
    add_bullets(slide, Inches(0.9), Inches(3.0), Inches(11.6), Inches(3.5), [
        "The policy predicts small end-effector displacements instead of six coupled joint angles.",
        "Inverse kinematics inside the environment converts Cartesian targets into joint commands.",
        "This reduces the search space and helps the agent focus on task-level decisions: move, align, close, lift, and carry.",
        "The gripper channel explicitly learns when to close or release.",
    ], size=18)

    # 5
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "4. Why Reward Shaping Is Necessary", "Sparse terminal reward is not enough for this task")
    add_bullets(slide, Inches(0.8), Inches(1.4), Inches(5.4), Inches(4.8), [
        "The full task chain is long: approach -> align -> contact -> grasp -> lift -> transport -> place.",
        "A pure terminal reward would be too sparse because random exploration almost never solves the whole task.",
        "Therefore, we decompose success into meaningful intermediate progress signals.",
        "The reward function tells the policy not only what success is, but also what partial progress looks like.",
    ], size=18)
    box(slide, Inches(6.55), Inches(1.55), Inches(5.6), Inches(4.7), (255, 255, 255))
    add_text(slide, Inches(6.85), Inches(1.95), Inches(5.0), Inches(0.3), "Task decomposition", size=19, bold=True, color=(117, 15, 33))
    steps = [
        "Approach the cup",
        "Make stable two-finger contact",
        "Grasp and lift",
        "Move to hover point",
        "Move to place center",
        "Release and settle",
    ]
    y = 2.45
    for item in steps:
        box(slide, Inches(7.0), Inches(y), Inches(4.7), Inches(0.46), (236, 243, 252))
        add_text(slide, Inches(7.18), Inches(y + 0.1), Inches(4.3), Inches(0.2), item, size=15, color=(48, 62, 80))
        y += 0.62

    # 6
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "5. Reward Components", "Dense reward terms for grasping and placing")
    left_items = [
        "approach_reward: positive if the gripper gets closer to the cup",
        "distance_penalty: negative if the gripper stays far away",
        "contact_bonus: rewards left contact, right contact, and especially both contacts",
        "grasp_bonus: rewards valid attachment after contact checks",
        "lift_reward / lifted_bonus: rewards vertical lifting progress and successful lifting",
    ]
    right_items = [
        "place_reward / carry_bonus: rewards movement toward hover and place targets",
        "hover_reward: rewards maintaining a lifted posture while holding the cup",
        "release_bonus: small bonus for releasing in the correct zone",
        "success_bonus: large terminal reward for completed pick or place success",
        "collision_penalty / step_penalty / premature_lift_penalty: punish unsafe or inefficient behavior",
    ]
    add_bullets(slide, Inches(0.8), Inches(1.5), Inches(5.9), Inches(4.8), left_items, size=16)
    add_bullets(slide, Inches(6.8), Inches(1.5), Inches(5.8), Inches(4.8), right_items, size=16)
    add_text(slide, Inches(0.95), Inches(6.15), Inches(11.5), Inches(0.4),
             "In short: the reward is dense enough to guide learning, but still aligned with the final task objective.", size=16, bold=True, color=(117, 15, 33), align=PP_ALIGN.CENTER)

    # 7
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "6. Pick vs. Pick-Place Reward Emphasis", "The two stages share structure but use different priorities")
    box(slide, Inches(0.8), Inches(1.45), Inches(5.7), Inches(4.9), (237, 245, 255))
    add_text(slide, Inches(1.05), Inches(1.8), Inches(5.0), Inches(0.35), "Stage 1: pick", size=21, bold=True, color=(33, 77, 128))
    add_bullets(slide, Inches(1.05), Inches(2.25), Inches(4.9), Inches(3.5), [
        "High weight on approach, contact, grasp, and lift.",
        "Goal: learn a real grasp instead of pushing the object.",
        "Success is defined by lifting the cup above the target height.",
    ], size=17)
    box(slide, Inches(6.8), Inches(1.45), Inches(5.7), Inches(4.9), (255, 245, 236))
    add_text(slide, Inches(7.05), Inches(1.8), Inches(5.0), Inches(0.35), "Stage 2: pick_place", size=21, bold=True, color=(142, 74, 25))
    add_bullets(slide, Inches(7.05), Inches(2.25), Inches(4.9), Inches(3.5), [
        "Keep grasping terms, but add hover, carry, and place terms.",
        "Use an intermediate hover target to reduce difficulty.",
        "Success is defined by releasing the cup inside the fixed place region.",
    ], size=17)

    # 8
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "7. False Success Prevention", "Reward design was also used to remove cheating behaviors")
    add_bullets(slide, Inches(0.8), Inches(1.45), Inches(11.5), Inches(4.8), [
        "Early in development, some trajectories looked successful but actually pushed the cup instead of grasping it.",
        "We corrected this by requiring valid two-finger contact before the environment allows attachment.",
        "The reward now explicitly favors bilateral contact and lifting, instead of mere object motion.",
        "This change made the task more honest and harder, but also much more meaningful.",
    ], size=18)
    box(slide, Inches(2.2), Inches(5.35), Inches(3.7), Inches(0.8), (254, 236, 236))
    add_text(slide, Inches(2.45), Inches(5.62), Inches(3.2), Inches(0.2), "Push / scrape / fake success", size=17, bold=True, color=(164, 30, 54), align=PP_ALIGN.CENTER)
    arrow(slide, Inches(6.0), Inches(5.48), Inches(0.65), Inches(0.28), (155, 169, 187))
    box(slide, Inches(6.8), Inches(5.35), Inches(4.2), Inches(0.8), (235, 245, 236))
    add_text(slide, Inches(7.08), Inches(5.62), Inches(3.6), Inches(0.2), "Two-finger grasp + lift success", size=17, bold=True, color=(27, 111, 57), align=PP_ALIGN.CENTER)

    # 9
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg(slide)
    title(slide, "8. Policy Learning Summary", "What the policy is actually learning from our reward function")
    add_bullets(slide, Inches(0.85), Inches(1.45), Inches(11.4), Inches(4.9), [
        "Which motion reduces the cup distance most effectively",
        "How to align the gripper to create stable bilateral contact",
        "When to close the gripper and when to continue lifting",
        "How to carry the cup toward the hover and place regions without dropping it",
        "How to avoid collisions, useless motion, and premature lifting",
    ], size=18)
    add_text(slide, Inches(1.0), Inches(6.15), Inches(11.0), Inches(0.4),
             "The key idea is simple: reward shaping translates our task knowledge into a trainable optimization signal.", size=17, bold=True, color=(117, 15, 33), align=PP_ALIGN.CENTER)

    prs.save(str(OUTPUT_PPT))

    script = """# 强化学习奖励函数讲稿（中文，对应英文PPT）

## Slide 1 题目页
这一部分我主要介绍我们在玻璃杯抓取任务中，是如何设计强化学习里的 state、action、reward 和 policy 的。因为这个任务难点不只是让机械臂动起来，而是要让它学会真正抓住玻璃杯、抬起来，再搬运到指定位置。

## Slide 2 RL 闭环
这一页展示的是我们整个强化学习闭环。首先环境给出当前状态，也就是机械臂、夹爪、杯子和目标区域的信息；然后策略网络根据这个状态输出动作；动作在 PyBullet 里执行之后，环境会根据结果计算奖励；最后 PPO 再根据奖励更新策略。也就是说，我们的训练本质上就是在不断重复“观察、决策、执行、打分、更新”这个过程。

## Slide 3 State 设计
在状态设计上，我们没有直接把图像送进网络，而是使用了结构化的几何状态。这里面包含夹爪中心位置、六个关节角、杯子相对夹爪的位置、放置目标相对杯子的位置、夹爪开合宽度，以及三个任务标志位。这样做的好处是状态更紧凑，训练更稳定，也更适合我们当前这个仿真任务。

## Slide 4 Action 设计
在动作设计上，我们没有继续用六个关节角直接控制，而是改成了四维的末端笛卡尔动作，也就是 dx、dy、dz 和 gripper_delta。前面三个控制末端怎么移动，最后一个控制夹爪开合。然后环境内部再通过逆运动学把它转成关节控制。这样一来，策略不需要直接学复杂的关节耦合，而是更容易学到“往哪走、什么时候夹”的任务级行为。

## Slide 5 为什么要做奖励塑形
如果这个任务只在最后成功时给一次奖励，会非常难学。因为随机策略几乎不可能偶然完成“接近、对准、接触、抓住、抬起、搬运、放下”这么长的动作链。所以我们必须做奖励塑形，也就是把整个任务拆解成很多中间目标，让策略在每一个阶段都有学习信号。

## Slide 6 奖励项组成
我们的奖励函数是由很多部分组成的。比如 approach_reward 奖励机械臂更接近杯子，distance_penalty 惩罚它离目标太远，contact_bonus 奖励左右手指接触，grasp_bonus 奖励形成有效抓取，lift_reward 和 lifted_bonus 奖励抬升行为。到了放置阶段，还会有 hover、carry、place 相关的奖励，最后再加上 success_bonus 作为终点奖励。同时，如果机械臂碰桌子、动作无效、或者还没抓住就乱抬，也会被罚分。

## Slide 7 Pick 和 Pick-Place 的区别
我们把任务分成两个阶段。第一阶段是 pick，重点是学会真正抓起来，所以它更强调接近、双指接触和抬升。第二阶段是 pick_place，在保留抓取能力的基础上，再强调悬停、搬运和最终放置。也就是说，这两个阶段的奖励结构相似，但是权重重点不同。

## Slide 8 防止伪成功
这一页很重要。因为我们在实验过程中发现，早期有些轨迹看起来像成功了，但其实只是把杯子推走了，并没有真正夹住。后来我们就修改了环境和奖励逻辑，要求左右两指都要形成有效接触，才能进入抓取成功的状态。这样做虽然让训练更难了，但结果也更真实、更有说服力。

## Slide 9 总结
最后总结一下，我们的策略网络真正学到的，不只是某一个动作，而是一整套行为逻辑：什么时候靠近、怎么对准、什么时候闭合夹爪、怎样稳定抬升、如何搬运到目标区域，以及如何避免碰撞和无效动作。换句话说，这套奖励函数其实就是把我们的任务理解，翻译成了强化学习可以优化的数学信号。
"""
    OUTPUT_SCRIPT.write_text(script, encoding="utf-8")


if __name__ == "__main__":
    build()
