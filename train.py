# -*- coding: utf-8 -*-
# 【02】使用ResNet神经网络完成垃圾分类图像分类任务
# 数据集: C:\Users\student\Downloads\datasets (battery/cans/cigarette/plastic_bottle/vegetables)
# 产出: 训练损失值+准确率曲线图、验证集单张图片分类识别结果、训练过程日志截图
import os, json, random, time, shutil
from collections import defaultdict
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

SEED = 42
DATA_DIR = r"C:\Users\student\Downloads\datasets"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
DESKTOP = r"C:\Users\student\Desktop"
EPOCHS = 10
BATCH = 32
IMG = 128
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(DESKTOP, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

CN = {"battery": "电池(有害垃圾)", "cans": "易拉罐(可回收物)",
      "cigarette": "烟头(其他垃圾)", "plastic_bottle": "塑料瓶(可回收物)",
      "vegetables": "蔬菜(厨余垃圾)"}

full = datasets.ImageFolder(DATA_DIR)
classes = full.classes
print("classes:", classes, "total:", len(full.samples))

by_cls = defaultdict(list)
for i, (_, y) in enumerate(full.samples):
    by_cls[y].append(i)
train_idx, val_idx = [], []
for y, idxs in by_cls.items():
    idxs = idxs.copy()
    random.shuffle(idxs)
    n_val = max(10, int(len(idxs) * 0.2))
    val_idx += idxs[:n_val]
    train_idx += idxs[n_val:]
print("train:", len(train_idx), "val:", len(val_idx))

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([
    transforms.Resize((IMG + 16, IMG + 16)),
    transforms.RandomCrop(IMG),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(), norm])
val_tf = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(), norm])

train_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=train_tf), train_idx)
val_ds = Subset(datasets.ImageFolder(DATA_DIR, transform=val_tf), val_idx)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
log_lines = []


def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)


def run_epoch(loader, train_mode):
    model.train(train_mode)
    tot_loss, tot_correct, tot_n = 0.0, 0, 0
    with torch.set_grad_enabled(train_mode):
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            tot_loss += loss.item() * y.size(0)
            tot_correct += (out.argmax(1) == y).sum().item()
            tot_n += y.size(0)
    return tot_loss / tot_n, tot_correct / tot_n


best_acc, best_epoch = 0.0, -1
t0 = time.time()
log("=" * 78)
log("ResNet18 垃圾分类训练  数据集: %s" % DATA_DIR)
log("train samples=%d  val samples=%d  epochs=%d  img=%d  batch=%d"
    % (len(train_idx), len(val_idx), EPOCHS, IMG, BATCH))
log("=" * 78)
for ep in range(1, EPOCHS + 1):
    te = time.time()
    tr_loss, tr_acc = run_epoch(train_loader, True)
    va_loss, va_acc = run_epoch(val_loader, False)
    scheduler.step()
    history["train_loss"].append(round(tr_loss, 4))
    history["train_acc"].append(round(tr_acc, 4))
    history["val_loss"].append(round(va_loss, 4))
    history["val_acc"].append(round(va_acc, 4))
    log("Epoch %02d/%d | train_loss %.4f  train_acc %.2f%% | val_loss %.4f  val_acc %.2f%% | %.0fs"
        % (ep, EPOCHS, tr_loss, tr_acc * 100, va_loss, va_acc * 100, time.time() - te))
    if va_acc > best_acc:
        best_acc, best_epoch = va_acc, ep
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_model.pth"))
log("-" * 78)
log("训练完成, 最佳验证准确率 %.2f%% (Epoch %d), 总耗时 %.1f 分钟"
    % (best_acc * 100, best_epoch, (time.time() - t0) / 60))

with open(os.path.join(OUT_DIR, "history.json"), "w", encoding="utf-8") as f:
    json.dump(history, f, ensure_ascii=False, indent=2)
with open(os.path.join(OUT_DIR, "train_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

# ---------- 曲线图 ----------
eps = list(range(1, EPOCHS + 1))
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(eps, history["train_loss"], "o-", label="训练集损失")
axes[0].plot(eps, history["val_loss"], "s-", label="验证集损失")
axes[0].set_title("训练损失值曲线")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].grid(alpha=0.3)
axes[0].legend()
axes[1].plot(eps, [a * 100 for a in history["train_acc"]], "o-", label="训练集准确率")
axes[1].plot(eps, [a * 100 for a in history["val_acc"]], "s-", label="验证集准确率")
axes[1].set_title("准确率曲线")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(alpha=0.3)
axes[1].legend()
fig.suptitle("ResNet18 垃圾分类任务 训练损失值与准确率曲线", fontsize=14)
fig.tight_layout()
curve_path = os.path.join(OUT_DIR, "训练损失值和准确率曲线图.png")
fig.savefig(curve_path, dpi=150)
plt.close(fig)

# ---------- 验证集单张分类识别 ----------
model.load_state_dict(torch.load(os.path.join(OUT_DIR, "best_model.pth"), map_location="cpu"))
model.eval()
pick = val_idx[random.Random(7).randrange(len(val_idx))]
img_path, true_label = full.samples[pick]
img = Image.open(img_path).convert("RGB")
x = val_tf(img).unsqueeze(0)
with torch.no_grad():
    prob = torch.softmax(model(x), dim=1)[0]
top3 = torch.topk(prob, 3)
pred = int(top3.indices[0])
conf = float(top3.values[0])
correct = "正确" if pred == true_label else "错误"
msg = ("验证集图片分类识别  |  图片: %s\n预测类别: %s  置信度: %.2f%%\n"
       "Top3: %s\n真实类别: %s   判定: %s"
       % (os.path.basename(img_path), classes[pred], conf * 100,
          "  ".join("%s %.1f%%" % (classes[int(i)], float(v) * 100)
                    for i, v in zip(top3.indices, top3.values)),
          classes[true_label], correct))
log(msg)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5),
                         gridspec_kw={"width_ratios": [1, 1.1]})
axes[0].imshow(img)
axes[0].set_title("验证集图片: %s" % os.path.basename(img_path))
axes[0].axis("off")
names = [classes[int(i)] for i in top3.indices]
vals = [float(v) * 100 for v in top3.values]
colors = ["#2e7d32" if int(i) == true_label else "#90a4ae" for i in top3.indices]
bars = axes[1].barh(names[::-1], vals[::-1], color=colors[::-1])
axes[1].set_xlim(0, 100)
axes[1].set_xlabel("置信度 (%)")
axes[1].set_title("模型预测 Top3 (绿色=真实类别)")
for b, v in zip(bars, vals[::-1]):
    axes[1].text(v + 1, b.get_y() + b.get_height() / 2, "%.1f%%" % v, va="center")
fig.suptitle("预测: %s  置信度 %.2f%%  |  真实: %s  |  判定: %s"
             % (CN.get(classes[pred], classes[pred]), conf * 100,
                CN.get(classes[true_label], classes[true_label]), correct), fontsize=13)
fig.tight_layout()
pred_path = os.path.join(OUT_DIR, "验证集分类识别结果.png")
fig.savefig(pred_path, dpi=150)
plt.close(fig)

# ---------- 训练过程日志截图 ----------
font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 18)
lines = log_lines
W = max(font.getlength(l) for l in lines) + 60
H = 30 * (len(lines) + 2) + 40
canvas = Image.new("RGB", (int(W), H), (24, 26, 35))
draw = ImageDraw.Draw(canvas)
draw.rectangle([0, 0, int(W), 34], fill=(45, 48, 60))
draw.text((20, 7), "C:\\Windows\\System32\\cmd.exe - python train.py", font=font, fill=(200, 205, 220))
y = 50
for l in lines:
    draw.text((24, y), l, font=font, fill=(190, 240, 190))
    y += 30
logshot = os.path.join(OUT_DIR, "训练过程日志截图.png")
canvas.save(logshot)

for p in (curve_path, pred_path, logshot):
    shutil.copy(p, os.path.join(DESKTOP, os.path.basename(p)))
with open(os.path.join(OUT_DIR, "train_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print("DONE. outputs ->", OUT_DIR, " screenshots ->", DESKTOP)
