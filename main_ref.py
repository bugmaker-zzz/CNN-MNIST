import torch
import numpy as np
import matplotlib
# 设置后端为 Agg，专为没有屏幕的Linux服务器生成图像
matplotlib.use('Agg')  
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision import datasets

# ==========================================
# 0. 设备与超参数准备
# ==========================================
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"当前使用的设备是: {device}")

batch_size = 64
EPOCH = 10  # 实验轮数

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = datasets.MNIST(root='./mnist_dataset', train=True, transform=transform, download=False)
test_dataset = datasets.MNIST(root='./mnist_dataset', train=False, transform=transform, download=False)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True) # 注意：这里为了每次预测看到不同的图，我改成了 shuffle=True

# 保存数据集样本图
fig = plt.figure(figsize=(8, 6))
for i in range(12):
    plt.subplot(3, 4, i+1)
    plt.tight_layout()
    plt.imshow(train_dataset.data[i], cmap='gray', interpolation='none')
    plt.title("Labels: {}".format(train_dataset.targets[i]))
    plt.xticks([])
    plt.yticks([])
plt.savefig('./results/0_mnist_samples.png', dpi=300)
plt.close()


# ==========================================
# 1. 定义模型
# ==========================================
class ConvNet(torch.nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(1, 10, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(10, 20, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(320, 50),
            # torch.nn.ReLU(),
            torch.nn.Linear(50, 10),
        )

    def forward(self, x):
        batch_size = x.size(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(batch_size, -1)
        x = self.fc(x)
        return x

# ==========================================
# 工具函数：计算梯度的 Frobenius 范数
# ==========================================
def get_frobenius_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2) 
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm

# ==========================================
# 核心函数：统一的训练和测试流程
# ==========================================
def run_experiment(lr, optimizer_name):
    print(f"\n--- 开始实验: Optimizer={optimizer_name}, LR={lr} ---")
    
    model = ConvNet().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    
    if optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.5)
    elif optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'AdaGrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=lr)
    elif optimizer_name == 'RMSProp':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError("不支持的优化器")

    history = {'train_acc': [], 'test_acc': [], 'train_loss': [], 'test_loss': [], 'grad_norm': []}

    for epoch in range(EPOCH):
        model.train()
        epoch_grad_norms = []
        epoch_train_loss = 0.0
        epoch_train_correct = 0
        epoch_train_total = 0
        
        for batch_idx, data in enumerate(train_loader, 0):
            inputs, target = data
            inputs, target = inputs.to(device), target.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, target)
            loss.backward()
            
            grad_norm = get_frobenius_norm(model)
            epoch_grad_norms.append(grad_norm)
            
            optimizer.step()
            
            epoch_train_loss += loss.item()
            _, predicted = torch.max(outputs.data, dim=1)
            epoch_train_total += target.size(0)
            epoch_train_correct += (predicted == target).sum().item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_acc = 100 * epoch_train_correct / epoch_train_total
        avg_grad_norm = sum(epoch_grad_norms) / len(epoch_grad_norms)

        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['grad_norm'].append(avg_grad_norm)

        # 测试集部分
        model.eval()
        epoch_test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for data in test_loader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                
                loss = criterion(outputs, labels)
                epoch_test_loss += loss.item()

                _, predicted = torch.max(outputs.data, dim=1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                
        avg_test_loss = epoch_test_loss / len(test_loader)
        test_acc = 100 * test_correct / test_total
        
        history['test_loss'].append(avg_test_loss)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch [{epoch+1}/{EPOCH}] | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.2f}% | F-Norm: {avg_grad_norm:.4f}")

    # 修改点：把训练好的 model 也作为返回值交出去，用来做最终测试可视化
    return history, model


# ==========================================
# 实验报告画图与最终测试可视化
# ==========================================
if __name__ == '__main__':
    results_lr = {}
    results_opt = {}
    best_model = None  # 用来保存性能最好的模型做可视化
    global_best_acc = 0.0  # 用来记录全局最佳准确率

    # --- 实验 1: 比较不同的学习速率 (SGD) ---
    learning_rates = [0.1, 0.01, 0.001]
    for lr in learning_rates:
        history, _ = run_experiment(lr=lr, optimizer_name='SGD')
        results_lr[f'SGD_lr={lr}'] = history

    # --- 实验 2: 比较不同的优化器 (lr=0.001) ---
    optimizers = ['SGD', 'Adam', 'AdaGrad', 'RMSProp']
    for opt in optimizers:
        history, trained_model = run_experiment(lr=0.001, optimizer_name=opt)
        results_opt[opt] = history
        
        # --- 动态根据测试集最终准确率选取最佳模型 ---
        final_test_acc = history['test_acc'][-1] # 获取该模型最后一轮的测试集准确率
        if final_test_acc > global_best_acc:
            global_best_acc = final_test_acc
            best_model = trained_model
            best_opt_name = opt  # 记录是哪个优化器赢了
            
    print(f"\n最佳模型是使用 [{best_opt_name}] 优化器训练的，准确率达 {global_best_acc:.2f}%")

    print("\n所有实验训练完毕，正在分别保存图表...")

    # ---------- 开始保存各类图表 ----------
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, EPOCH+1), results_opt['SGD']['grad_norm'], marker='o', color='purple')
    plt.title("Gradient Frobenius Norm Validation (SGD, lr=0.001)")
    plt.xlabel('Epoch')
    plt.ylabel('Average Gradient Frobenius Norm')
    plt.grid(True)
    plt.savefig('./results/1_gradient_frobenius_norm_SGD.png', dpi=300)
    plt.close()

    # 学习率对比系列
    plt.figure(figsize=(8, 6))
    for label, history in results_lr.items():
        plt.plot(range(1, EPOCH+1), history['train_acc'], marker='s', label=label)
    plt.title("Train Accuracy for Different Learning Rates (SGD)")
    plt.xlabel('Epoch')
    plt.ylabel('Train Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/2a_lr_train_acc.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_lr.items():
        plt.plot(range(1, EPOCH+1), history['test_acc'], marker='^', label=label)
    plt.title("Test Accuracy for Different Learning Rates (SGD)")
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/2b_lr_test_acc.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_lr.items():
        plt.plot(range(1, EPOCH+1), history['train_loss'], marker='o', linestyle='--', label=label)
    plt.title("Train Loss for Different Learning Rates (SGD)")
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/2c_lr_train_loss.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_lr.items():
        plt.plot(range(1, EPOCH+1), history['test_loss'], marker='x', linestyle=':', label=label)
    plt.title("Test Loss for Different Learning Rates (SGD)")
    plt.xlabel('Epoch')
    plt.ylabel('Test Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/2d_lr_test_loss.png', dpi=300)
    plt.close()

    # 优化器对比系列
    plt.figure(figsize=(8, 6))
    for label, history in results_opt.items():
        plt.plot(range(1, EPOCH+1), history['train_acc'], marker='s', label=label)
    plt.title("Train Accuracy for Different Optimizers (lr=0.001)")
    plt.xlabel('Epoch')
    plt.ylabel('Train Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/3a_opt_train_acc.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_opt.items():
        plt.plot(range(1, EPOCH+1), history['test_acc'], marker='^', label=label)
    plt.title("Test Accuracy for Different Optimizers (lr=0.001)")
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/3b_opt_test_acc.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_opt.items():
        plt.plot(range(1, EPOCH+1), history['train_loss'], marker='o', linestyle='--', label=label)
    plt.title("Train Loss for Different Optimizers (lr=0.001)")
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/3c_opt_train_loss.png', dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    for label, history in results_opt.items():
        plt.plot(range(1, EPOCH+1), history['test_loss'], marker='x', linestyle=':', label=label)
    plt.title("Test Loss for Different Optimizers (lr=0.001)")
    plt.xlabel('Epoch')
    plt.ylabel('Test Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/3d_opt_test_loss.png', dpi=300)
    plt.close()

    # ===============================================================
    # 终极可视化：提取10张图片测试最佳模型的识别效果 (新增内容)
    # ===============================================================
    print("\n正在生成最终的模型预测可视化图...")
    best_model.eval()
    
    # 从测试集 loader 中提取一个 batch 的数据
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    
    # 转移到设备进行预测
    images_device, labels_device = images.to(device), labels.to(device)
    with torch.no_grad():
        outputs = best_model(images_device)
        _, predicted = torch.max(outputs, 1)

    # 准备画图，选前 10 张图片
    fig = plt.figure(figsize=(12, 5))
    for i in range(10):
        ax = plt.subplot(2, 5, i+1)
        # 把张量转换回 numpy 并在 cpu 上显示
        img = images[i][0].numpy() 
        true_label = labels[i].item()
        pred_label = predicted[i].item()
        
        plt.imshow(img, cmap='gray', interpolation='none')
        
        # 判断预测是否正确，正确用绿色字体，错误用红色字体
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f"Pred: {pred_label} | True: {true_label}", color=color, fontweight='bold')
        
        plt.xticks([])
        plt.yticks([])

    plt.tight_layout()
    plt.savefig('./results/4_final_predictions_visualization.png', dpi=300)
    plt.close()
    
    print("图表已全部保存完毕！最终预测可视化保存在results文件夹下")