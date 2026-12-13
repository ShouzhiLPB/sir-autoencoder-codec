# Projet SIR — Codec ảnh dựa trên Autoencoder

> INSA Lyon, 4TC, 2026–2027. Mục tiêu: tự xây dựng **toàn bộ chuỗi codec** bằng PyTorch. Codec nhận một ảnh, ghi ra một **file nén**, rồi **dựng lại ảnh chỉ từ file đó**. Hiệu năng được so sánh với JPEG.

---

## 0. Tổng quan chuỗi xử lý

```
      ENCODE  ·  lệnh `encode`                DECODE  ·  lệnh `decode`

  ┌──────────────────────────────┐        ┌──────────────────────────────┐
  │         x  (ảnh gốc)         │        │       x̂  (ảnh tái tạo)       │
  └───────────────┬──────────────┘        └───────────────▲──────────────┘
                  │                                       │
  ┌───────────────▼──────────────┐        ┌───────────────┴──────────────┐
  │        Encoder nơ-ron        │        │        Decoder nơ-ron        │
  └───────────────┬──────────────┘        └───────────────▲──────────────┘
                  │ z_e (float)                           │ z_q
  ┌───────────────▼──────────────┐        ┌───────────────┴──────────────┐
  │         Lượng tử hóa         │        │        Giải lượng tử         │
  │                              │        │      hoặc tra codebook       │
  └───────────────┬──────────────┘        └───────────────▲──────────────┘
                  │ ký hiệu rời rạc                       │ ký hiệu rời rạc
  ┌───────────────▼──────────────┐        ┌───────────────┴──────────────┐
  │    Nén không mất dữ liệu     │        │    Đọc header + giải nén     │
  │     (zlib / bz2 / lzma)      │        │     (zlib / bz2 / lzma)      │
  └───────────────┬──────────────┘        └───────────────▲──────────────┘
                  │                                       │
                  │     ┌──────────────────────────┐      │
                  └────►│           FILE           │──────┘
                        │    header + bitstream    │
                        └──────────────────────────┘
```

Hai nghĩa của từ "encoder" cần phân biệt:

- **Encoder nơ-ron**: nửa đầu của autoencoder, biến $x$ thành $z_e$.
- **Encoder của codec** (lệnh `encode`): gồm encoder nơ-ron, lượng tử hóa, nén không mất dữ liệu và ghi file.

Lệnh `decode` cũng vậy: gồm đọc file, giải nén, giải lượng tử hoặc tra codebook, rồi chạy decoder nơ-ron.

**Hai đại lượng đo xuyên suốt dự án:**

$$\text{bpp} = \frac{\text{số bit của file}}{H \times W}, \qquad \text{PSNR} = 10\log_{10}\frac{255^2}{\text{MSE}(x,\hat{x})}$$

Để so sánh: ảnh RGB gốc không nén chiếm $24$ bpp.

---

## 1. Kiến trúc Autoencoder

### 1.1 Nguyên lý

- **Encoder** $g_a$ (*analysis transform*): $z_e = g_a(x;\phi)$, giảm độ phân giải không gian và tăng số kênh.
- **Decoder** $g_s$ (*synthesis transform*): $\hat{x} = g_s(z_q;\theta)$, là phiên bản đối xứng (gương) của encoder.
- **Nút cổ chai** (*bottleneck*, *espace latent*): tensor $z$ có kích thước $\frac{H}{f}\times\frac{W}{f}\times D$, trong đó $f$ là hệ số giảm mẫu và $D$ là số kênh latent.

Encoder và decoder được **huấn luyện cùng nhau** với hàm mất mát tái tạo:

$$\mathcal{L}_{\text{rec}} = \frac{1}{N}\sum_{i}\|x_i - g_s(g_a(x_i))\|_2^2$$

### 1.2 Kiến trúc đề xuất (theo slide SIR / bài báo VQ-VAE)

Ví dụ với ảnh đầu vào $128\times128\times3$ và hệ số giảm mẫu $f = 4$:

**Encoder**

| # | Lớp | Tham số | Kích thước đầu ra |
|---|---|---|---|
| 0 | Input | — | $128\times128\times3$ |
| 1 | Conv2d + ReLU | kernel $4\times4$, stride 2, padding 1, $3\to C$ | $64\times64\times C$ |
| 2 | Conv2d + ReLU | kernel $4\times4$, stride 2, padding 1, $C\to C$ | $32\times32\times C$ |
| 3 | ResBlock ×2 | ReLU, conv $3\times3$, ReLU, conv $1\times1$, cộng skip | $32\times32\times C$ |
| 4 | Conv2d | kernel $1\times1$, $C\to D$ | $32\times32\times D$ = **$z_e$** |

**Bottleneck / Lượng tử hóa:** thay đổi theo từng bước (xem các bước 2, 3 và 6).

**Decoder** (gương của encoder)

| # | Lớp | Tham số | Kích thước đầu ra |
|---|---|---|---|
| 0 | Input $z_q$ | — | $32\times32\times D$ |
| 1 | Conv2d | kernel $3\times3$, padding 1, $D\to C$ | $32\times32\times C$ |
| 2 | ResBlock ×2 | như bên encoder | $32\times32\times C$ |
| 3 | ConvTranspose2d + ReLU | kernel $4\times4$, stride 2, padding 1, $C\to C$ | $64\times64\times C$ |
| 4 | ConvTranspose2d | kernel $4\times4$, stride 2, padding 1, $C\to 3$ | $128\times128\times3$ |
| 5 | Sigmoid | đưa đầu ra về $[0,1]$ | **$\hat{x}$** |

Giá trị gợi ý: $C = 128$ (hoặc 256 nếu GPU đủ mạnh). $D$ là siêu tham số quyết định trực tiếp bitrate.

Muốn nén mạnh hơn thì thêm một tầng giảm mẫu nữa ($f = 8$, latent $16\times16\times D$), và thêm một tầng ConvTranspose tương ứng ở decoder.

### 1.3 Khung code PyTorch

```python
import torch
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(), nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(), nn.Conv2d(c, c, 1),
        )
    def forward(self, x):
        return x + self.block(x)

class Encoder(nn.Module):
    def __init__(self, C=128, D=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, C, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(C, C, 4, stride=2, padding=1), nn.ReLU(),
            ResBlock(C), ResBlock(C), nn.ReLU(),
            nn.Conv2d(C, D, 1),
        )
    def forward(self, x):
        return self.net(x)          # z_e : (B, D, H/4, W/4)

class Decoder(nn.Module):
    def __init__(self, C=128, D=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(D, C, 3, padding=1),
            ResBlock(C), ResBlock(C), nn.ReLU(),
            nn.ConvTranspose2d(C, C, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(C, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )
    def forward(self, z):
        return self.net(z)          # x_hat : (B, 3, H, W)

class AutoEncoder(nn.Module):
    def __init__(self, C=128, D=8, quantizer=None):
        super().__init__()
        self.enc, self.dec = Encoder(C, D), Decoder(C, D)
        self.quantizer = quantizer  # None (bước 2), STE-round (bước 3), VQ (bước 6)
    def forward(self, x):
        z = self.enc(x)
        if self.quantizer is not None:
            z = self.quantizer(z)
        return self.dec(z)
```

### 1.4 Bitrate theo kiến trúc

Với latent $\frac{H}{f}\times\frac{W}{f}\times D$, mỗi giá trị chiếm $b$ bit, **trước khi nén không mất dữ liệu**:

$$\text{bpp} = \frac{D \cdot b}{f^2}$$

| $f$ | $D$ | float32 ($b=32$) | float16 | int8 | int4 |
|---|---|---|---|---|---|
| 4 | 64 | 128 | 64 | 32 | 16 |
| 4 | 8 | 16 | 8 | 4 | 2 |
| 8 | 16 | 8 | 4 | 2 | 1 |

Với VQ-VAE, mỗi vị trí không gian lưu một chỉ số: $\text{bpp} = \dfrac{\log_2 K}{f^2}$. Ví dụ $f=4$, $K=512$ cho $9/16 \approx 0{,}56$ bpp.

---

## 2. Bảy bước thực hiện

### Bước 1 — Làm quen và chuẩn bị dữ liệu

**Mục tiêu:** hiểu nguyên lý autoencoder, có một pipeline train chạy được.

**Việc cần làm:**
- Chọn bộ ảnh công khai, đủ nhỏ cho GPU cục bộ. Gợi ý: DIV2K, CLIC, hoặc một tập con ImageNet / COCO để train. Dùng **Kodak** (24 ảnh $768\times512$) làm tập test chuẩn.
- Tiền xử lý: crop ngẫu nhiên $128\times128$ (hoặc $256\times256$), lật ngang, chuẩn hóa về $[0,1]$.
- Viết `Dataset`, `DataLoader` và vòng lặp train (Adam, learning rate khoảng $10^{-4}$, loss MSE).
- Tách tập train / validation / test. Ảnh test **không được** nằm trong tập train.

**Kết quả cần có:** đường cong loss, vài ảnh tái tạo đầu tiên.

---

### Bước 2 — Autoencoder đơn giản, latent lưu nguyên float32

**Mục tiêu:** đo kích thước thực tế khi lưu $z_e$ mà không xử lý gì thêm.

**Việc cần làm:**
- Train autoencoder ở mục 1 với `quantizer=None`.
- Ghi $z_e$ ra file (ví dụ `z.numpy().astype(np.float32).tobytes()`) và đo số byte.
- Tính bpp và PSNR. So sánh với kích thước PNG/BMP gốc.
- Thử nhiều giá trị $D$ (và $f$) khác nhau.

**Nhận xét cần rút ra:** với $D$ lớn, file **có thể lớn hơn ảnh gốc**, ví dụ 128 bpp so với 24 bpp. Giảm số chiều thôi là chưa đủ để nén, nên phải giảm cả số bit cho mỗi giá trị.

---

### Bước 3 — Giảm độ chính xác của latent (lượng tử hóa vô hướng)

**Mục tiêu:** chuyển float32 sang float16, int8 rồi int4, và so sánh PTQ với QAT.

**Lượng tử hóa đều trên $b$ bit** (với khoảng $[z_{\min}, z_{\max}]$ lưu trong header):

$$q = \text{round}\!\left(\frac{z - z_{\min}}{z_{\max}-z_{\min}}\,(2^b-1)\right), \qquad \hat{z} = z_{\min} + \frac{q}{2^b-1}(z_{\max}-z_{\min})$$

Phía decoder phải **giải lượng tử** $q \to \hat{z}$ trước khi đưa vào mạng.

**a) PTQ (post-training quantization):** dùng nguyên mô hình đã train ở bước 2, chỉ làm tròn latent lúc encode. Cách này đơn giản, nhưng decoder chưa từng "thấy" latent bị làm tròn.

**b) QAT (quantization-aware training):** đưa phép làm tròn vào ngay trong lúc train. Vấn đề là $\frac{\partial\,\text{round}(z)}{\partial z} = 0$ hầu như ở mọi điểm, nên dùng **straight-through estimator (STE)**: lượt forward làm tròn thật, lượt backward coi như hàm đồng nhất.

```python
def ste_round(z):
    return z + (torch.round(z) - z).detach()
```

Để chặn khoảng giá trị, có thể đặt $z = s \cdot \tanh(\cdot)$ hoặc `clamp` trước khi làm tròn. Cách khác là cộng nhiễu đều $\mathcal{U}(-\tfrac12,\tfrac12)$ khi train, như trong bài của Ballé et al.

**Kết quả cần có:** bảng hoặc đồ thị PSNR theo số bit cho PTQ và QAT. QAT thường giảm chất lượng ít hơn nhiều ở 4 bit.

---

### Bước 4 — Nén không mất dữ liệu cho latent

**Mục tiêu:** giảm thêm kích thước file bằng cách khai thác phân bố không đều của các giá trị đã lượng tử.

**Việc cần làm:**
- Nén chuỗi byte của $q$ bằng `zlib`, `bz2`, `lzma` và so sánh tỷ lệ nén.
- Tính **entropy thực nghiệm** của các ký hiệu, đây là giới hạn dưới lý thuyết (Shannon):

$$H = -\sum_{j=1}^{L} p_j\log_2 p_j \ \text{(bit/ký hiệu)}, \qquad \text{perplexity} = 2^{H}$$

- So sánh số bit thực tế mỗi ký hiệu sau zlib/bz2/lzma với $H$. Có thể tính $H$ riêng theo từng kênh latent.
- Lưu ý: int4 nên **đóng gói 2 giá trị vào 1 byte** trước khi nén.

**Câu hỏi để phân tích:** vì sao bộ nén tổng quát không đạt được $H$? (Gợi ý: header, cách chúng mô hình hóa dữ liệu, kích thước khối.) Có thể giảm $H$ bằng cách nào? (Gợi ý: thêm số hạng bitrate vào loss, xem phần mở rộng.)

---

### Bước 5 — Định dạng file và công cụ dòng lệnh

**Mục tiêu:** có một codec dùng được thật: `encode` cho ra file, `decode` dựng lại ảnh.

**Header tối thiểu (ví dụ):**

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| Magic number | 4 byte (`b"SIRC"`) | nhận diện định dạng |
| Version | uint8 | phiên bản định dạng |
| Mode | uint8 | float32 / float16 / int8 / int4 / VQ |
| Compressor | uint8 | none / zlib / bz2 / lzma |
| $H, W$ ảnh | 2 × uint16 | kích thước ảnh gốc |
| $h, w, D$ latent | 3 × uint16 | kích thước latent |
| $z_{\min}, z_{\max}$ | 2 × float32 | để giải lượng tử (nếu cần) |
| $K$ | uint16 | kích thước codebook (chế độ VQ) |
| Payload | bytes | dữ liệu latent đã nén |

Dùng `struct.pack` / `struct.unpack` để ghi và đọc header. Trọng số mô hình và codebook **không** nằm trong file: chúng được coi là có sẵn ở cả hai phía (giống bảng lượng tử chuẩn của JPEG).

**Công cụ CLI:**

```bash
python codec.py encode  input.png  output.sirc  --mode int8 --compressor lzma
python codec.py decode  output.sirc  reconstructed.png
```

**Lưu ý:** ảnh có kích thước không chia hết cho $f$ thì cần *padding* trước khi encode và cắt bỏ sau khi decode, dựa vào $H, W$ trong header.

---

### Bước 6 — VQ-VAE: lượng tử hóa bằng từ điển

**Mục tiêu:** thay lượng tử hóa vô hướng bằng lượng tử hóa vector, và chỉ lưu **chỉ số**.

**Nguyên lý:** codebook $E = \{e_1,\dots,e_K\} \subset \mathbb{R}^D$. Mỗi vector $z_e$ tại một vị trí không gian ($D$ chiều) được thay bằng từ mã gần nhất:

$$k = \arg\min_j \|z_e(x) - e_j\|_2, \qquad z_q(x) = e_k$$

File chỉ lưu bản đồ chỉ số $k$ (kích thước $32\times32$), mỗi chỉ số tốn $\lceil\log_2 K\rceil$ bit. Decoder tra $e_k$ trong codebook rồi đưa vào mạng.

**Hàm mất mát** ($\text{sg}$ = stop-gradient, trong PyTorch là `.detach()`):

$$\mathcal{L} = \underbrace{\|x-\hat{x}\|_2^2}_{\text{tái tạo}} + \underbrace{\|\text{sg}[z_e] - e_k\|_2^2}_{\text{codebook}} + \beta\underbrace{\|z_e - \text{sg}[e_k]\|_2^2}_{\text{commitment}}, \qquad \beta \approx 0{,}25$$

Gradient đi qua phép chọn $\arg\min$ cũng bằng STE: `z_q = z_e + (e_k - z_e).detach()`.

```python
class VectorQuantizer(nn.Module):
    def __init__(self, K=512, D=64, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(K, D)
        self.codebook.weight.data.uniform_(-1/K, 1/K)
        self.beta = beta
    def forward(self, z_e):                          # (B, D, h, w)
        B, D, h, w = z_e.shape
        z = z_e.permute(0, 2, 3, 1).reshape(-1, D)   # (B*h*w, D)
        dist = torch.cdist(z, self.codebook.weight)  # (B*h*w, K)
        idx = dist.argmin(dim=1)                     # chỉ số cần lưu
        e_k = self.codebook(idx)
        loss = ((z.detach() - e_k) ** 2).mean() \
             + self.beta * ((z - e_k.detach()) ** 2).mean()
        z_q = z + (e_k - z).detach()                 # STE
        z_q = z_q.view(B, h, w, D).permute(0, 3, 1, 2)
        return z_q, loss, idx.view(B, h, w)
```

**Khảo sát ảnh hưởng của $K$** (ví dụ $K \in \{16, 64, 256, 512, 1024\}$):
- $K$ nhỏ: ít bit, sai số lượng tử lớn.
- $K$ lớn: sai số nhỏ hơn, nhiều bit hơn, và nguy cơ **nhiều từ mã không bao giờ được dùng** (*codebook collapse*).
- Cần đo: PSNR, bpp, **tỷ lệ sử dụng codebook** và **perplexity** của các chỉ số. Nén thêm các chỉ số bằng zlib/lzma rồi so sánh với $H$ (như bước 4).

**Phương án thay thế: FSQ (Finite Scalar Quantization).** Chặn biên từng chiều rồi làm tròn về $L$ mức: $\hat{z}_i = \text{round}\!\big(\tfrac{L-1}{2}\tanh(z_i)\big)$. Codebook là ngầm định với $L^D$ phần tử, không cần học, loss chỉ còn phần tái tạo.

---

### Bước 7 — Đánh giá và so sánh với JPEG

**Mục tiêu:** vẽ đường cong **rate–distortion** (PSNR theo bpp) và so sánh với JPEG.

**Việc cần làm:**
- Trên tập test (ví dụ Kodak), với mỗi cấu hình (mức bit ở bước 3, bộ nén ở bước 4, giá trị $K$ ở bước 6), tính bpp **từ kích thước file thật, kể cả header**, và PSNR trung bình.
- JPEG: dùng Pillow với `quality` từ 5 đến 95, lưu ra file, đo bpp và PSNR.
  ```python
  img.save(buf, format="JPEG", quality=q); bpp = 8 * len(buf.getvalue()) / (W * H)
  ```
- Vẽ tất cả các đường trên **cùng một đồ thị** PSNR (dB) theo bpp.
- So sánh trực quan: các ảnh crop cạnh nhau **ở cùng bpp**, chỉ ra loại artefact khác nhau (khối $8\times8$ và ringing ở JPEG, mờ ở autoencoder).
- (Tùy chọn) Thêm MS-SSIM, chỉ số tương quan tốt hơn với cảm nhận của mắt người.

**Kết quả cần có:** đồ thị rate–distortion, bảng tổng hợp, và bảng phân tích (*grille d'analyse*) nêu đóng góp của từng khâu.

---

## 3. Hướng mở rộng (tùy tiến độ)

- **Thêm số hạng bitrate vào loss** (đánh đổi rate–distortion, theo Ballé et al. / Agustsson et al.):
  $$\mathcal{L} = D + \lambda R \quad\text{hoặc}\quad R + \lambda D, \qquad R \approx -\mathbb{E}\big[\log_2 p(\hat{z})\big]$$
  Mỗi giá trị $\lambda$ cho một điểm trên đường cong.
- **Tự viết mã Huffman** cho các ký hiệu và so sánh với zlib và $H$.
- **Export ONNX** cho encoder/decoder.
- **Trình xem ảnh PyQt** đọc trực tiếp file `.sirc`.
- **Plug-in GIMP** để mở và lưu định dạng này.

---

## 4. Ràng buộc và sản phẩm nộp

**Ràng buộc**
- Mọi thành phần (mô hình, lượng tử hóa, định dạng file) phải **tự viết** bằng Python/PyTorch, không dùng thư viện learned compression có sẵn (ví dụ CompressAI).
- Mô hình và dữ liệu phải vừa với GPU cục bộ.
- Quản lý mã nguồn bằng **git**.

**Sản phẩm nộp**
- Code có quản lý phiên bản: train, encode/decode, đánh giá.
- Mô hình đã train và các file nén mẫu.
- Báo cáo và bảng phân tích.
- Demo cuối dự án.

## 5. Tài liệu tham khảo

1. J. Ballé, V. Laparra, E. P. Simoncelli. *End-to-end optimized image compression*. ICLR 2017.
2. A. van den Oord, O. Vinyals, K. Kavukcuoglu. *Neural Discrete Representation Learning* (VQ-VAE). NeurIPS 2017.
3. E. Agustsson et al. *Soft-to-Hard Vector Quantization for End-to-End Learning Compressible Representations*. NeurIPS 2017.
4. F. Mentzer, D. Minnen, E. Agustsson, M. Tschannen. *Finite Scalar Quantization: VQ-VAE Made Simple*. 2023.
