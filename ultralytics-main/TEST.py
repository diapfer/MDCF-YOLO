import os

from timm.optim.adamp import projection

# 必须放在 import torch 和 ultralytics 之前！
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from ultralytics import YOLO

def start_evaluation():
    # 1. 模型路径（建议用反斜杠 r'' 或者是 正斜杠 /）
    # model_path = r'Lyolo_Ablation/LSOYOLO_N_VISDRONE/weights/best.pt'
    # model_path = r'DGCA_YOLO_Ablation/only_skfusion2/weights/best.pt'
    # model_path = r'compare/yolov8s/weights/best.pt'
    # model_path = r'KFC_YOLO_Ablation/yolov8s_LDCNHead_DW/weights/best.pt'
    model_path = YOLO(r"GMSC_ablation/GDP—GHOST_DYConv/weights/best.pt")
    print(f"正在加载模型: {model_path}")

    # 直接实例化模型，并明确声明任务类型
    model = YOLO(model_path, task='detect')
    # 2. 运行评估
    metrics = model.val(
        data='data.yaml', #tinyperson.yaml data.yaml  tomato.yaml AI-TOD.yaml
        split='val',    # 对应 data.yaml 中的 test 路径 data.yaml
        imgsz=640,      # 提高分辨率，挽救小目标
        batch=1,         # 1024 比较吃显存，3060 建议先设为 4 保证不崩
        device=0,
        workers=0,       # 如果 Windows 报错，先设为 0（虽然慢一点但最稳）
        save_json=True,
        project="save_json",
        name="GDP—GHOST",
    )

    # 3. 结果打印
    print(f"评估完成！最终指标如下：")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP75: {metrics.box.map75:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

if __name__ == '__main__':
    # Windows 环境下必须加这一行
    start_evaluation() 