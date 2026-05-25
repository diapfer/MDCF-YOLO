import os

# 【第一步】必须放在最顶端，解决 OMP Error #15 导致的崩溃
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import warnings
import torch

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # --- 1. 环境自检区 ---
    print("=" * 30)
    gpu_available = torch.cuda.is_available()
    print(f"是否检测到显卡: {gpu_available}")
    if gpu_available:
        print(f"当前使用的显卡: {torch.cuda.get_device_name(0)}")
        device_id = 0
    else:
        print("警告：使用 CPU 训练效率极低！")
        device_id = 'cpu'
    print("=" * 30)

    # --- 2. 模型加载区 ---
    # 方式1：加载官方模型结构文件（YAML），此时模型参数是随机初始化的，不含权重
    model = YOLO('yolov8s_MDCF_yolo.yaml')
    # model = YOLO('KFC-YOLO/yolov8s_no_attention.yaml')
    # print(model.cfg)  # 实际cfg路径
    # print(model.model.model[-1].__class__.__name__)  # 最后一层类名
    # 断点训练
    # last_weights =''
    #
    # if os.path.exists(last_weights):
    #     model = YOLO(last_weights)
    #     print(f"检测到中断权重，准备从 {last_weights} 恢复训练...")
    # else:
    #     model = YOLO('yolo11n.pt')
    #     print("未检测到中断权重，将从预训练权重开始新训练。")

    # --- 3. 训练配置区 ---
    results = model.train(

        data='data.yaml', #visdrone data.yaml tinyperson.yaml  tomato.yaml AI-TOD.yaml
        epochs=300,
        batch=4,
        imgsz=640,
        workers=2,
        device=device_id,

        # --- 论文核心参数区 ---
        optimizer='SGD',
        lr0=0.01,
        weight_decay=0.0005,
        momentum=0.937,
        # --------------------

        amp=True,  # 自动混合精度训练。
        plots=True,
        project='DGCA_YOLO_Ablation',
        name='MDCFyolo_sk_fusion',  # 每次换模块前都要记得换个名字
        exist_ok=False,  # 不覆盖同名文件夹。
        cache=True,  # 数据缓存

        # 【核心修改】开启断点续训
        #  resume=True
    )

