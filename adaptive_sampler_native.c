/* MIT. Fixed geometry for Adaptive Frame Sampling 1.0. No persistent state. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#define W 192
#define H 108
typedef unsigned char Byte;

static int order(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double middle(double *x, int n) {
  if (!n)
    return 0;
  qsort(x, n, sizeof(double), order);
  return (x[n / 2] + x[(n - 1) / 2]) / 2;
}

/* Index blocks in current-image coordinates. Negative scores denote unknown. */
API void vw_blocks(const Byte *p, const Byte *y, const Byte *pm, const Byte *ym,
                   int dx, int dy, double *d, double *summary) {
  double delta[432], valid[432];
  int count = 0, pos = 0, neg = 0;
  for (int i = 0; i < 432; i++) {
    int sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, n = 0;
    int bx = (i % 24) * 8, by = (i / 24) * 6;
    for (int r = by; r < by + 6; r++) {
      if (r - dy < 0 || r - dy >= H)
        continue;
      for (int c = bx; c < bx + 8; c++) {
        if (c - dx < 0 || c - dx >= W)
          continue;
        int a = (r - dy) * W + c - dx, b = r * W + c;
        if (!pm[a] || !ym[b])
          continue;
        int u = p[a], v = y[b];
        n++;
        sx += u;
        sy += v;
        xx += u * u;
        yy += v * v;
        xy += u * v;
      }
    }
    if (n < 24) {
      d[i] = -1;
      continue;
    }
    double x1 = (double)sx / n, y1 = (double)sy / n;
    double vx = (double)xx / n - x1 * x1, vy = (double)yy / n - y1 * y1,
           cov = (double)xy / n - x1 * y1;
    delta[i] = valid[count++] = y1 - x1;
    pos += sy > sx;
    neg += sy < sx;
    double loss = 1 - (2 * cov + 58.5225) / (vx + vy + 58.5225);
    d[i] = 0.8 * (loss > 1 ? 1 : (loss < 0 ? 0 : loss));
  }
  double g = middle(valid, count);
  summary[0] = g;
  summary[1] = count ? (double)(g > 0 ? pos : neg) / count : 0;
  for (int i = 0; i < 432; i++)
    if (d[i] >= 0) {
      double offset = fabs(delta[i] - g) / 32;
      d[i] += 0.2 * (offset > 1 ? 1 : offset);
    }
}

API int vw_jitter(const Byte *p, const Byte *y, const Byte *pm,
                  const Byte *ym) {
  double best = 1e9, base = 1e9;
  int result = 4;
  for (int k = 0; k < 9; k++) {
    int shift = k % 3 - 1 + (k / 3 - 1) * W, err = 0, n = 0;
    for (int r = 2; r < H; r += 4)
      for (int c = 2; c < W; c += 4) {
        int i = r * W + c;
        if (ym[i] && pm[i - shift]) {
          err += abs(p[i - shift] - y[i]);
          n++;
        }
      }
    if (!n)
      continue;
    double e = (double)err / n;
    if (k == 4)
      base = e;
    if (e < best) {
      best = e;
      result = k;
    }
  }
  return base > 0 && base < 1e9 && best <= 0.75 * base ? result : 4;
}

static void pool(const Byte *src, double *dst) {
  for (int r = 0; r < H; r += 2)
    for (int c = 0; c < W; c += 2) {
      int i = r * W + c;
      *dst++ = (src[i] + src[i + 1] + src[i + W] + src[i + W + 1]) * 0.25;
    }
}
static int clear(const Byte *m, int x, int y) {
  for (int r = y - 14; r < y + 14; r++)
    for (int c = x - 20; c < x + 20; c++)
      if (!m[r * W + c])
        return 0;
  return 1;
}
static int search(const double *p, const double *y, int w, int start, int *u,
                  int *v, int coarse) {
  double patch[64], sum = 0, sq = 0;
  int n = 0;
  for (int r = 0; r < 8; r++)
    for (int c = 0; c < 8; c++) {
      double z = p[start + w * r + c];
      patch[n++] = z;
      sum += z;
      sq += z * z;
    }
  double mean = sum / 64;
  if (coarse && sq / 64 - mean * mean < 36)
    return 0;
  int cx = *u, cy = *v, rx = coarse ? 6 : 1, ry = coarse ? 3 : 1;
  double best = 1e9, next = 1e9;
  for (int b = cy - ry; b <= cy + ry; b++)
    for (int a = cx - rx; a <= cx + rx; a++) {
      int j = start + b * w + a;
      double s = 0, err = 0;
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++)
          s += y[j + r * w + c];
      double adjust = s / 64 - mean;
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) {
          double z = fabs(patch[8 * r + c] - y[j + r * w + c] + adjust);
          err += z > 32 ? 32 : z;
        }
      if (err < best) {
        next = best;
        best = err;
        *u = a;
        *v = b;
      } else if (err < next)
        next = err;
    }
  return coarse ? (abs(*u) < 6 && abs(*v) < 3 && next - best >= 128)
                : best <= 768;
}

API int vw_votes(const Byte *p, const Byte *y, const Byte *pm, const Byte *ym,
                 int *votes) {
  double a[W * H / 4], b[W * H / 4], fullp[W * H], fully[W * H];
  pool(p, a);
  pool(y, b);
  for (int i = 0; i < W * H; i++) {
    fullp[i] = p[i];
    fully[i] = y[i];
  }
  int rows[] = {16, 40, 68, 92}, n = 0;
  for (int i = 0; i < 4; i++)
    for (int x = 24; x < W; x += 48) {
      int r = rows[i], u = 0, v = 0;
      if (!clear(pm, x, r) || !clear(ym, x, r))
        continue;
      if (!search(a, b, W / 2, (r / 2 - 4) * (W / 2) + x / 2 - 4, &u, &v, 1))
        continue;
      u *= 2;
      v *= 2;
      if (search(fullp, fully, W, (r - 4) * W + x - 4, &u, &v, 0)) {
        votes[n++] = u;
        votes[n++] = v;
      }
    }
  return n / 2;
}

/* Partition source pixel centres into disjoint bins. Replicate on upsampling.
 */
API void vw_reduce(const Byte *rgb, const Byte *valid, int stride, int left,
                   int top, int width, int height, int ow, int oh, int channels,
                   Byte *out, Byte *mask) {
  for (int row = 0; row < oh; row++)
    for (int col = 0; col < ow; col++) {
      int x0 = col * width / ow, x1 = (col + 1) * width / ow;
      int y0 = row * height / oh, y1 = (row + 1) * height / oh;
      if (x1 == x0)
        x1++;
      if (y1 == y0)
        y1++;
      int64_t a = 0, b = 0, c = 0, n = 0;
      for (int r = y0; r < y1; r++) {
        size_t i = (size_t)(r + top) * stride + x0 + left;
        for (int x = x0; x < x1; x++, i++) {
          if (valid && !valid[i])
            continue;
          n++;
          a += rgb[3 * i];
          b += rgb[3 * i + 1];
          c += rgb[3 * i + 2];
        }
      }
      int j = row * ow + col;
      if (!n)
        continue;
      mask[j] = 1;
      if (channels == 1)
        out[j] = (Byte)((299 * a + 587 * b + 114 * c + 500 * n) / (1000 * n));
      else {
        out[3 * j] = (Byte)((a + n / 2) / n);
        out[3 * j + 1] = (Byte)((b + n / 2) / n);
        out[3 * j + 2] = (Byte)((c + n / 2) / n);
      }
    }
}

/* Fixed-size RGB HUD features. -1 means no measurable channel. */
API double vw_hp(const Byte *rgb, const Byte *mask) {
  int filled = 0;
  for (int x = 0; x < 128; x++) {
    int n = 0, hits = 0;
    for (int y = 0; y < 12; y++) {
      int i = y * 128 + x;
      if (!mask[i])
        continue;
      int r = rgb[3 * i], g = rgb[3 * i + 1], b = rgb[3 * i + 2];
      int high = r > g ? r : g, low = r < g ? r : g;
      n++;
      hits += high >= 90 && high > 1.25 * b && high > 1.2 * low;
    }
    if (!n)
      return -1;
    if (filled == x && hits * 2 > n)
      filled++;
  }
  return filled / 128.0;
}

API double vw_local(const Byte *a, const Byte *b, const Byte *mask, int width,
                    int height) {
  double peak = -1;
  for (int row = 0; row < height; row += 6)
    for (int col = 0; col < width; col += 8) {
      for (int c = 0; c < 3; c++) {
        int sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, n = 0;
        for (int r = row; r < row + 6 && r < height; r++)
          for (int x = col; x < col + 8 && x < width; x++) {
            int j = r * width + x;
            if (!mask[j])
              continue;
            int u = a[3 * j + c], v = b[3 * j + c];
            n++;
            sx += u;
            sy += v;
            xx += u * u;
            yy += v * v;
            xy += u * v;
          }
        if (n < 24)
          continue;
        double mx = (double)sx / n, my = (double)sy / n;
        double variance = (double)(xx + yy) / n - mx * mx - my * my,
               cov = (double)xy / n - mx * my;
        double loss = 1 - (2 * cov + 58.5225) / (variance + 58.5225);
        double offset = fabs(mx - my) / 32;
        double value = .8 * (loss > 1 ? 1 : (loss < 0 ? 0 : loss)) +
                       .2 * (offset > 1 ? 1 : offset);
        if (value > peak)
          peak = value;
      }
    }
  return peak;
}
