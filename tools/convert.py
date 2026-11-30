"""Spleeter 4stems(Deezer, MIT) TF 체크포인트 → PyTorch → ONNX.
입력  mag  [1, 2, T=512, F=1536]  (채널, 프레임, 주파수 — 섞인 소리 크기 스펙트로그램)
출력  mask [1, 2, T, F]           드럼 비율 마스크 = drums^2 / (vocals^2+drums^2+bass^2+other^2)
          (spleeter model/__init__.py _build_masks, separation_exponent 2, EPSILON 1e-10)
검증: 같은 가중치로 tf.nn 원시 연산(=TF의 'same' 패딩 규칙 그대로)과 값을 비교한다.
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import tensorflow as tf

CK, OUT = sys.argv[1], sys.argv[2]
T, F = 512, 1536
INSTR = ['vocals', 'drums', 'bass', 'other']
FILT = [16, 32, 64, 128, 256, 512]
EPS_BN = 1e-3
r = tf.train.load_checkpoint(CK)
W = lambda k: r.get_tensor(k)
cn = lambda i: 'conv2d' if i == 0 else f'conv2d_{i}'
tn = lambda i: 'conv2d_transpose' if i == 0 else f'conv2d_transpose_{i}'
bn = lambda i: 'batch_normalization' if i == 0 else f'batch_normalization_{i}'


def same_pad(n, k, s, d=1):
    ke = (k - 1) * d + 1
    out = -(-n // s)
    tot = max((out - 1) * s + ke - n, 0)
    return tot // 2, tot - tot // 2


class BN(nn.Module):
    def __init__(s, name):
        super().__init__()
        g, b, m, v = (torch.tensor(W(f'{name}/{x}')) for x in ('gamma', 'beta', 'moving_mean', 'moving_variance'))
        sc = g / torch.sqrt(v + EPS_BN)
        s.register_buffer('a', sc.view(1, -1, 1, 1)); s.register_buffer('b', (b - m * sc).view(1, -1, 1, 1))
    def forward(s, x): return x * s.a + s.b


class Conv(nn.Module):        # TF Conv2D 'same', 5x5 stride 2 (또는 마지막 4x4 dilation 2)
    def __init__(s, name, k, st, d=1):
        super().__init__()
        w = torch.tensor(W(f'{name}/kernel')).permute(3, 2, 0, 1).contiguous()
        s.c = nn.Conv2d(w.shape[1], w.shape[0], k, st, 0, d); s.c.weight.data = w
        s.c.bias.data = torch.tensor(W(f'{name}/bias')); s.k, s.st, s.d = k, st, d
    def forward(s, x):
        ph = same_pad(x.shape[2], s.k, s.st, s.d); pw = same_pad(x.shape[3], s.k, s.st, s.d)
        return s.c(Fn.pad(x, (pw[0], pw[1], ph[0], ph[1])))


class Deconv(nn.Module):      # TF Conv2DTranspose 'same' 5x5 stride 2 → 출력 2n, 앞에서 1 잘라냄
    def __init__(s, name):
        super().__init__()
        w = torch.tensor(W(f'{name}/kernel')).permute(3, 2, 0, 1).contiguous()   # [kh,kw,out,in] → [in,out,kh,kw]
        s.c = nn.ConvTranspose2d(w.shape[0], w.shape[1], 5, 2, 0); s.c.weight.data = w
        s.c.bias.data = torch.tensor(W(f'{name}/bias'))
    def forward(s, x):
        h, w = x.shape[2], x.shape[3]
        y = s.c(x)
        b = 1   # 'same' 앞 패딩(전체 3 → 앞 1, 뒤 2)
        return y[:, :, b:b + 2 * h, b:b + 2 * w]


class UNet(nn.Module):
    def __init__(s, i):
        super().__init__()
        c0, t0, b0 = 7 * i, 6 * i, 12 * i
        s.enc = nn.ModuleList(Conv(cn(c0 + j), 5, 2) for j in range(6))
        s.ebn = nn.ModuleList(BN(bn(b0 + j)) for j in range(6))
        s.dec = nn.ModuleList(Deconv(tn(t0 + j)) for j in range(6))
        s.dbn = nn.ModuleList(BN(bn(b0 + 6 + j)) for j in range(6))
        s.last = Conv(cn(c0 + 6), 4, 1, 2)
    def forward(s, x):
        convs, h = [], x
        for j in range(6):
            c = s.enc[j](h); convs.append(c); h = Fn.elu(s.ebn[j](c))
        u = convs[5]
        for j in range(6):
            u = s.dbn[j](Fn.elu(s.dec[j](u)))
            if j < 5: u = torch.cat([convs[4 - j], u], 1)
        return torch.sigmoid(s.last(u)) * x


class Drums(nn.Module):
    def __init__(s):
        super().__init__(); s.u = nn.ModuleList(UNet(i) for i in range(4))
    def forward(s, mag):
        o = [u(mag) for u in s.u]
        tot = o[0] ** 2 + o[1] ** 2 + o[2] ** 2 + o[3] ** 2 + 1e-10
        return (o[1] ** 2 + 1e-10 / 4) / tot


# 이름 확인 — 악기 i의 마지막 BN이 채널 1개여야 한다
for i in range(4):
    assert W(f'{bn(12 * i + 11)}/gamma').shape == (1,), i
    assert W(f'{cn(7 * i + 6)}/kernel').shape == (4, 4, 1, 2), i

m = Drums().eval()

# ── TF 원시 연산 참조 (한 악기) ──
def tf_unet(x, i):
    c0, t0, b0 = 7 * i, 6 * i, 12 * i
    def bnf(h, n): return tf.nn.batch_normalization(h, W(f'{n}/moving_mean'), W(f'{n}/moving_variance'), W(f'{n}/beta'), W(f'{n}/gamma'), EPS_BN)
    convs, h = [], x
    for j in range(6):
        c = tf.nn.conv2d(h, W(f'{cn(c0+j)}/kernel'), 2, 'SAME') + W(f'{cn(c0+j)}/bias'); convs.append(c)
        h = tf.nn.elu(bnf(c, bn(b0 + j)))
    u = convs[5]
    for j in range(6):
        k = W(f'{tn(t0+j)}/kernel'); sh = tf.shape(u)
        u = tf.nn.conv2d_transpose(u, k, [sh[0], sh[1] * 2, sh[2] * 2, k.shape[2]], 2, 'SAME') + W(f'{tn(t0+j)}/bias')
        u = bnf(tf.nn.elu(u), bn(b0 + 6 + j))
        if j < 5: u = tf.concat([convs[4 - j], u], -1)
    y = tf.nn.conv2d(u, W(f'{cn(c0+6)}/kernel'), 1, 'SAME', dilations=2) + W(f'{cn(c0+6)}/bias')
    return tf.sigmoid(y) * x

rng = np.random.default_rng(0)
x = (np.abs(rng.standard_normal((1, T, F, 2))) * 2).astype(np.float32)   # TF: NHWC
outs = [tf_unet(x, i).numpy() for i in range(4)]
tot = sum(o ** 2 for o in outs) + 1e-10
ref = ((outs[1] ** 2 + 1e-10 / 4) / tot).transpose(0, 3, 1, 2)
with torch.no_grad():
    got = m(torch.tensor(x.transpose(0, 3, 1, 2))).numpy()
    u0 = m.u[1](torch.tensor(x.transpose(0, 3, 1, 2))).numpy()
print('드럼 U-Net 최대 차이', float(np.abs(u0 - outs[1].transpose(0, 3, 1, 2)).max()))
print('마스크 최대 차이', float(np.abs(got - ref).max()))

torch.onnx.export(m, torch.zeros(1, 2, T, F), OUT, input_names=['mag'], output_names=['mask'],
                  opset_version=17, dynamo=False, do_constant_folding=True)
import onnxruntime as ort
s = ort.InferenceSession(OUT, providers=['CPUExecutionProvider'])
import time; t0 = time.time()
o = s.run(None, {'mag': x.transpose(0, 3, 1, 2).copy()})[0]
print('ONNX 마스크 최대 차이', float(np.abs(o - ref).max()), '· 한 구간', round(time.time() - t0, 2), '초')
