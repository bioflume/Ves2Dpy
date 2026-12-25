/* Velocity that vesicles induce on each other; used by contact_test.py on the CPU.
   Sources: n points, or nf refined points for the pairs marked in near (B x B).
   e: relative error (B*B entries into rows of 2n) or NULL. Coordinates (B, 2n), x first. */
#include <math.h>
#include <string.h>
#include <stdint.h>

static inline double ln(double v)
{   /* relative accuracy 1e-12, vectorises */
    int64_t b; memcpy(&b, &v, 8);
    int64_t k = (b - 0x3fe6a09e667f3bcdLL) >> 52;
    b -= k << 52; double m; memcpy(&m, &b, 8);
    double s = (m - 1) / (m + 1), z = s * s;
    return k * 0.693147180559945309 + 2 * s * (1 + z * (1./3 + z * (1./5 + z * (1./7 + z * (1./9
           + z * (1./11 + z * (1./13 + z * (1./15 + z * (1./17)))))))));
}

void induced(int B, int n, const double *X, const double *Q, int nf, const double *Xf, const double *Qf,
             const unsigned char *near, const int *row, const double *e, double *V)
{
    memset(V, 0, sizeof(double) * 2 * B * n);
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < B; i++)
        for (int j = 0; j < B; j++) {
            if (i == j) continue;
            int f = near[i * B + j], m = f ? nf : n;
            const double *x = (f ? Xf : X) + 2 * j * m, *q = (f ? Qf : Q) + 2 * j * m;
            const double *y = x + m, *p = q + m;
            for (int t = 0; t < n; t++) {
                double a = X[2 * i * n + t], b = X[2 * i * n + n + t], u = 0, v = 0;
#pragma omp simd reduction(+ : u, v)
                for (int s = 0; s < m; s++) {
                    double dx = a - x[s], dy = b - y[s], r2 = dx * dx + dy * dy;
                    double c = (dx * q[s] + dy * p[s]) / r2, l = 0.5 * ln(r2);
                    u += c * dx - l * q[s];
                    v += c * dy - l * p[s];
                }
                int r = e ? row[i * B + j] : -1;
                double g = 1 / (4 * M_PI), eu = r < 0 ? 1 : 1 + e[2 * n * r + t], ev = r < 0 ? 1 : 1 + e[2 * n * r + n + t];
                V[2 * i * n + t] += g * eu * u;
                V[2 * i * n + n + t] += g * ev * v;
            }
        }
}
