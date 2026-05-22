![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/59b4282488ef463da0c5bd782418b0ff.png)
大规模图像建筑裂缝检测图像数据集、人工智能数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8f0149cd01784c5ba7105bf9d793cfe0.png)

20 地上设施（公路桥梁、铁路桥梁、水坝（墙）、挡土墙）和地下 SOC 设施（公路/铁路隧道、地铁、水隧道）；韩国40 个市、县、区 SOC 设施的数据，并考虑多样性分布；10种裂纹/缺陷（裂纹、网状裂纹、分层、剥落、泛白、漏水、钢筋外露、材料分离、提升、损坏）。数据集使用拍摄设备直接采集，主要记录灾害安全环境525000例格式为jpg；标签数据以折线和多边形记录525000例，格式为json；![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4bbcf45036b64e7494b3be7a23901d74.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cfa882cfa22a43c19a810997edf9eed9.png)
好的，让我们详细讨论如何使用YOLOv8训练一个建筑裂缝检测数据集。假设你的数据集已经按照以下结构组织，并且标注文件是JSON格式的。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/96704ece0997419683f1c499ecd78c6a.png)

### 数据集准备

确保你的数据集按照以下结构组织：

```
crack_dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

### 数据集标注

确保你的数据集已经标注，并且标注文件是JSON格式的。每个标注文件包含以下格式：

```json
{
  "shapes": [
    {
      "label": "Crack",
      "points": [[x1, y1], [x2, y2], ...],
      "group_id": null,
      "shape_type": "polygon",
      "flags": {}
    },
    ...
  ],
  "imagePath": "path_to_image.jpg",
  "imageData": null
}
```

### 数据配置文件 (`data.yaml`)

创建一个`data.yaml`文件，用于配置数据集：

```yaml
train: ./crack_dataset/images/train
val: ./crack_dataset/images/val
test: ./crack_dataset/images/test

nc: 10  # 类别数量（10类）
names: ['Crack', 'Mesh Crack', 'Delamination', 'Spalling', 'Efflorescence', 'Leakage', 'Rebar Exposure', 'Material Separation', 'Lifting', 'Damage']  # 类别名称
```

### 数据预处理

#### 1. 确保数据集划分正确

确保你的数据集已经正确划分成训练集、验证集和测试集。如果需要，可以使用Python脚本进行数据集划分。

#### 2. 将JSON标注文件转换为YOLO格式

使用Python脚本将JSON格式的标注文件转换为YOLO格式的txt文件。以下是一个示例脚本：

```python
import json
import os
import cv2
import numpy as np

def json_to_yolo(json_path, img_path, output_dir):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    img = cv2.imread(img_path)
    height, width, _ = img.shape
    
    with open(os.path.join(output_dir, os.path.basename(json_path).replace('.json', '.txt')), 'w') as f:
        for shape in data['shapes']:
            label = shape['label']
            points = np.array(shape['points'])
            x, y, w, h = cv2.boundingRect(points)
            
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            
            class_id = data['names'].index(label)
            
            f.write(f"{class_id} {x_center} {y_center} {w_norm} {h_norm}\n")

# 示例用法
prepare_data('./raw_data/train', './crack_dataset', split='train')
prepare_data('./raw_data/val', './crack_dataset', split='val')
prepare_data('./raw_data/test', './crack_dataset', split='test')
```

### 安装YOLOv8

确保你已经安装了YOLOv8。你可以使用以下命令安装：

```bash
pip install ultralytics
```

### 训练模型

使用以下命令训练模型：

```bash
python train.py --data ./crack_dataset/data.yaml --img 512 --batch 16 --epochs 100 --name yolov8_crack_detection --weights yolov8n.pt
```

### 示例代码

#### 6.1. 数据预处理示例

```python
import os
import shutil

def prepare_data(input_dir, output_dir, split='train'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            label_path = os.path.join(input_dir, filename.replace('.jpg', '.json'))
            if os.path.exists(label_path):
                shutil.copy(img_path, os.path.join(output_dir, 'images', split))
                shutil.copy(label_path, os.path.join(output_dir, 'labels', split))

# 示例用法
prepare_data('./raw_data/train', './crack_dataset', split='train')
prepare_data('./raw_data/val', './crack_dataset', split='val')
prepare_data('./raw_data/test', './crack_dataset', split='test')
```

#### 6.2. 将JSON标注文件转换为YOLO格式

```python
import json
import os
import cv2
import numpy as np

def json_to_yolo(json_path, img_path, output_dir):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    img = cv2.imread(img_path)
    height, width, _ = img.shape
    
    with open(os.path.join(output_dir, os.path.basename(json_path).replace('.json', '.txt')), 'w') as f:
        for shape in data['shapes']:
            label = shape['label']
            points = np.array(shape['points'])
            x, y, w, h = cv2.boundingRect(points)
            
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            
            class_id = data['names'].index(label)
            
            f.write(f"{class_id} {x_center} {y_center} {w_norm} {h_norm}\n")

# 示例用法
json_to_yolo('./crack_dataset/labels/train/001.json', './crack_dataset/images/train/001.jpg', './crack_dataset/labels/train')
```

### 评估模型

评估训练好的模型：

```bash
python val.py --data ./crack_dataset/data.yaml --weights runs/train/yolov8_crack_detection/weights/best.pt
```

### 使用模型进行检测

假设你已经训练好了模型，并且保存了权重文件（例如`best.pt`），你可以使用以下代码进行检测：

```python
import cv2
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/train/yolov8_crack_detection/weights/best.pt')

# 加载图片
image_path = 'path_to_your_image.jpg'
image = cv2.imread(image_path)

# 进行检测
results = model(image)

# 显示结果
for result in results:
    boxes = result.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        label = model.names[int(box.cls[0])]
        cv2.putText(image, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# 显示图像
cv2.imshow('Detection Result', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 总结

通过上述步骤，你可以使用YOLOv8训练一个高精度的模型来检测建筑裂缝。确保数据集标注正确，并且模型训练参数设置合理，可以进一步提高模型的精度。


