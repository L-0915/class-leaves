import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
from torch.utils.data import random_split


# 定义残差块
class Residual(nn.Module):
    def __init__(self, input_channels, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, num_channels, kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1)
        if use_1x1conv:
            self.conv3 = nn.Conv2d(input_channels, num_channels, kernel_size=1, stride=strides)
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.conv3(X)
        Y += X
        return F.relu(Y)  # 将激活函数放在与X相加之后


blk = Residual(3, 3)
X = torch.rand(4, 3, 6, 6)
Y = blk(X)
print(Y.shape)
# 通道加倍，减半输出的高和宽。
blk = Residual(3, 6, use_1x1conv=True, strides=2)
# blk(X).shape

# ResNet模型
b1 = nn.Sequential(nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                   nn.BatchNorm2d(32), nn.ReLU(),
                   nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                   nn.BatchNorm2d(64), nn.ReLU(),
                   nn.MaxPool2d(kernel_size=3, stride=2, padding=1))


def resnet_block(input_channels, num_channels, num_residuals, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:  # 大块里的第一个残差块和不是b2，执行高宽减半
            blk.append(Residual(input_channels, num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels, num_channels))
    return blk


b2 = nn.Sequential(*resnet_block(64, 64, 2, first_block=True))  # 高宽不变
b3 = nn.Sequential(*resnet_block(64, 128, 2))
b4 = nn.Sequential(*resnet_block(128, 256, 2))
b5 = nn.Sequential(*resnet_block(256, 512, 2))
b6 = nn.Sequential(*resnet_block(512, 1024, 2))

net = nn.Sequential(b1, b2, b3, b4, b5, b6,
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(), nn.Dropout(0.5), nn.Linear(1024, 176))
# 查看每一模块的形状
X = torch.rand(size=(1, 3, 224, 224))
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__, 'output shape:\t', X.shape)


# train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size, resize=96)


class TrainCSVImageDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data_frame = pd.read_csv(csv_file)
        # 创建字符串标签到整数的映射
        self.classes = sorted(self.data_frame['label'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        # print(f"发现 {len(self.classes)} 个类别: {self.classes}")
        # print(f"类别映射: {self.class_to_idx}")

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx]['image']
        label_str = self.data_frame.iloc[idx]['label']

        # 将字符串标签转换为整数
        label = self.class_to_idx[label_str]

        img_path = f"{self.img_dir}/{img_name}"
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # 确保标签是整数张量
        label = torch.tensor(label, dtype=torch.long)

        return image, label


# 测试集数据集类（无标签）
class TestCSVImageDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data_frame = pd.read_csv(csv_file)

        # 自动检测列名
        columns = self.data_frame.columns.tolist()
        print(f"测试CSV文件列名: {columns}")

        # 假设只有一列是文件名
        self.filename_col = columns[0]

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx][self.filename_col]

        img_path = f"{self.img_dir}/{img_name}"
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # 返回图像和伪标签（全0）
        # 注意：这不会影响训练，但会让评估函数正常工作
        pseudo_label = torch.tensor(0, dtype=torch.long)
        return image, img_name


def load_custom_data(batch_size, resize=96, data_dir='/commondocument/test01/test/classify-leaves', val_ratio=0.1):
    # 训练集的数据增强变换 - 针对树叶图像优化
    train_transform = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.RandomResizedCrop((96,96),scale=(0.1,1),ratio=(0.5,2)),
        transforms.RandomHorizontalFlip(p=0.3),  # 随机水平翻转 - 树叶通常对称
    
        transforms.RandomRotation(degrees=5),  # 随机旋转 ±15度 - 模拟不同角度
        transforms.ColorJitter(
            brightness=0.1,  # 亮度变化 - 模拟光照差异
            contrast=0.1,  # 对比度变化

            #hue=0.1             # 色调微调
        ),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),  # 随机平移 - 模拟拍摄位置变化
            scale=(0.9, 1.1)  # 随机缩放 - 模拟距离远近
        ),

        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 验证集和测试集的变换（不包含数据增强）
    val_test_transform = transforms.Compose([
        transforms.Resize((resize, resize)),
        # transforms.CenterCrop(resize),  # 固定的中心裁剪
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 训练集使用数据增强
    train_dataset = TrainCSVImageDataset(f'{data_dir}/train.csv', data_dir, train_transform)

    # 划分训练集和验证集
    train_size = int((1 - val_ratio) * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset2, val_dataset = random_split(train_dataset, [train_size, val_size])

    # 验证集和测试集不使用数据增强
    test_dataset = TestCSVImageDataset(f'{data_dir}/test.csv', data_dir, val_test_transform)

    val_iter = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    train_iter = DataLoader(train_dataset2, batch_size=batch_size, shuffle=True)
    test_iter = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"训练集大小: {len(train_dataset2)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")

    return train_iter, val_iter, test_iter


def train_with_early_stopping(net, train_iter, val_iter, num_epochs, lr, device):
    # 使用带权重衰减的优化器
    net = net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-6)
    # 使用余弦退火衰减：
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    # 早停参数
    best_val_acc = 0
    patience = 180
    counter = 0
    train_losses = []
    val_accuracies = []

    for epoch in range(num_epochs):
        # 训练阶段
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_iter):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        # 验证阶段
        net.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, targets in val_iter:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = net(inputs)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total

        train_losses.append(running_loss / len(train_iter))
        val_accuracies.append(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()  # 更新学习率
        print(f'Epoch: {epoch + 1}/{num_epochs}, Loss: {running_loss / len(train_iter):.4f}, '
              f'Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')

        # 早停检查
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0
            torch.save(net.state_dict(), 'best_model.pth')
            print(f'保存最佳模型，验证准确率: {val_acc:.2f}%')
        else:
            counter += 1
            if counter >= patience:
                print(f'早停于第 {epoch + 1} 个epoch')
                break

    # 加载最佳模型
    net.load_state_dict(torch.load('best_model.pth'))
    return train_losses, val_accuracies


# 训练
lr, num_epochs, batch_size = 0.001, 200, 256
# 使用方式
train_iter, val_iter, test_iter = load_custom_data(batch_size=batch_size, resize=224,
                                                   data_dir='/commondocument/test01/test/classify-leaves')

# d2l.train_ch6(net, train_iter, val_iter, num_epochs, lr,d2l.try_gpu())
# 使用自定义训练函数
train_losses, val_accuracies = train_with_early_stopping(
    net, train_iter, val_iter, num_epochs, lr, d2l.try_gpu()
)


# 1. 加载最佳模型
def load_trained_model(model_path, net):
    """加载训练好的模型"""
    net.load_state_dict(torch.load(model_path))
    return net


# 3. 生成预测结果的函数
def generate_kaggle_predictions(net, test_iter, device, train_dataset):
    """
    生成Kaggle提交所需的预测结果

    参数:
    - net: 神经网络模型
    - test_iter: 测试集数据加载器
    - device: 设备 (CPU/GPU)
    - train_dataset: 训练数据集实例，用于获取标签映射
    """
    net.eval()
    all_predictions = []
    all_filenames = []

    # 创建反向映射：从数字索引到字符串标签
    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}

    with torch.no_grad():
        for batch_idx, (data, filenames) in enumerate(test_iter):
            data = data.to(device)
            outputs = net(data)
            _, predicted = torch.max(outputs, 1)  # 获取预测类别索引

            # 将数字索引转换为字符串标签
            batch_predictions = [idx_to_class[idx.item()] for idx in predicted]

            all_predictions.extend(batch_predictions)
            all_filenames.extend(filenames)

            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                print(f'已处理 {batch_idx + 1} 个批次')

    return all_filenames, all_predictions


# 4. 创建提交文件的函数
def create_kaggle_submission(filenames, predictions, output_file='submission.csv'):
    """
    创建Kaggle提交文件

    参数:
    - filenames: 文件名列表
    - predictions: 预测标签列表
    - output_file: 输出文件名
    """
    # 创建DataFrame
    submission_df = pd.DataFrame({
        'image': filenames,
        'label': predictions
    })

    # 保存为CSV文件
    submission_df.to_csv(output_file, index=False)

    # 打印提交文件信息
    print(f"提交文件已保存为: {output_file}")
    print(f"总样本数: {len(submission_df)}")
    print("提交文件前5行:")
    print(submission_df.head())

    return submission_df


# 5. 主执行函数
def main():
    # 设置设备
    device = d2l.try_gpu()
    print(f"使用设备: {device}")

    # 加载训练时的数据变换（与验证集相同）
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 创建测试数据集（使用修改后的类）
    test_dataset = TestCSVImageDataset(
        '/commondocument/test01/test/classify-leaves/test.csv',
        '/commondocument/test01/test/classify-leaves',
        val_test_transform
    )

    # 创建测试集数据加载器
    test_iter = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 创建训练数据集实例（用于获取标签映射）
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_dataset_full = TrainCSVImageDataset(
        '/commondocument/test01/test/classify-leaves/train.csv',
        '/commondocument/test01/test/classify-leaves',
        train_transform
    )

    # 重新初始化网络结构（必须与训练时相同）
    # 注意：这里需要复制您训练时定义的网络结构
    net = nn.Sequential(b1, b2, b3, b4, b5, b6,
                        nn.AdaptiveAvgPool2d((1, 1)),
                        nn.Flatten(),
                        nn.Dropout(0.5),
                        nn.Linear(1024, 176))

    # 加载训练好的模型权重
    model_path = 'best_model.pth'
    print(f"加载模型: {model_path}")
    net = load_trained_model(model_path, net)
    net.to(device)

    # 生成预测
    print("开始生成预测...")
    filenames, predictions = generate_kaggle_predictions(
        net, test_iter, device, train_dataset_full
    )

    # 创建提交文件
    submission_file = 'kaggle_submission.csv'
    submission_df = create_kaggle_submission(filenames, predictions, submission_file)

    print("Kaggle提交文件准备完成！")
    print("下一步：")
    print("1. 登录Kaggle网站")
    print("2. 进入比赛页面")
    print("3. 点击 'Submit Predictions'")
    print("4. 上传生成的CSV文件")


# 执行主函数
if __name__ == "__main__":
    main()