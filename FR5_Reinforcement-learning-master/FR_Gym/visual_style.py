from __future__ import annotations


IRON_RED = [0.78, 0.12, 0.16, 1.0]
IRON_RED_DARK = [0.52, 0.05, 0.08, 1.0]
IRON_GOLD = [0.83, 0.67, 0.22, 1.0]
IRON_GUNMETAL = [0.16, 0.18, 0.22, 1.0]
IRON_SILVER = [0.76, 0.79, 0.84, 1.0]


def apply_jarvis_style(pybullet_client, body_id: int) -> None:
    """Apply a red-metallic visual theme to the FR5 robot body."""
    # Base link
    pybullet_client.changeVisualShape(
        body_id,
        -1,
        rgbaColor=IRON_GUNMETAL,
        specularColor=[0.35, 0.35, 0.4],
    )

    # Shoulder/arm links
    red_links = {0, 1, 2, 4, 6}
    dark_links = {3, 5}
    gold_links = {7}
    silver_links = {8, 9}

    joint_count = pybullet_client.getNumJoints(body_id)
    for link_index in range(joint_count):
        rgba = IRON_RED
        specular = [0.7, 0.25, 0.25]
        if link_index in dark_links:
            rgba = IRON_RED_DARK
            specular = [0.45, 0.18, 0.18]
        elif link_index in gold_links:
            rgba = IRON_GOLD
            specular = [0.8, 0.7, 0.35]
        elif link_index in silver_links:
            rgba = IRON_SILVER
            specular = [0.6, 0.62, 0.7]
        elif link_index not in red_links:
            rgba = IRON_GUNMETAL
            specular = [0.35, 0.35, 0.4]

        pybullet_client.changeVisualShape(
            body_id,
            link_index,
            rgbaColor=rgba,
            specularColor=specular,
        )
