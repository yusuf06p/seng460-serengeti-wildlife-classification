# Kaggle'da yeni bir hücreye olduğu gibi yapıştırıp çalıştır (3-4 dk sürer).
# Eğitim çalışıyorsa önce durdur (Interrupt).
import torch, timm, time
import torch.nn.functional as F

print('torch', torch.__version__, '| cuda', torch.version.cuda, '| cudnn', torch.backends.cudnn.version())
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('arch list:', torch.cuda.get_arch_list())
torch.backends.cudnn.benchmark = True

def bench(name, amp=True, cl=True, bs=32, h=288, w=384, steps=8):
    m = timm.create_model(name, pretrained=False, num_classes=6).cuda()
    x = torch.randn(bs, 3, h, w, device='cuda')
    y = torch.randint(0, 6, (bs,), device='cuda')
    if cl:
        m = m.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    for i in range(steps + 3):
        if i == 3:
            torch.cuda.synchronize(); t = time.time()
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    ips = bs * steps / (time.time() - t)
    print(f'{name:22s} amp={amp!s:5} channels_last={cl!s:5} | {ips:6.1f} img/s | 1 epoch ~{4800/ips:4.0f}s', flush=True)
    del m, opt, x
    torch.cuda.empty_cache()

for name in ['convnext_small', 'tf_efficientnetv2_s', 'resnet50']:
    for amp in [True, False]:
        for cl in [True, False]:
            try:
                bench(name, amp=amp, cl=cl)
            except Exception as e:
                print(f'{name} amp={amp} cl={cl} HATA: {e}', flush=True)
