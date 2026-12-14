#pragma once
// Native zero-Python JPEG/PNG image loader, PIL-compatible bicubic resizer,
// LocateAnything patchifier, tile splitter, and annotated PNG drawer.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>

extern "C" {
#include <jpeglib.h>
#include <png.h>
}

struct ImageRGB {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // H * W * 3, RGB interleaved

    uint8_t& at(int y, int x, int c) { return data[(size_t(y) * width + x) * 3 + c]; }
    uint8_t at(int y, int x, int c) const { return data[(size_t(y) * width + x) * 3 + c]; }
};

namespace imgio {

inline bool ends_with_ci(const std::string& s, const char* suf) {
    size_t slen = strlen(suf);
    if (s.size() < slen) return false;
    for (size_t i = 0; i < slen; ++i) {
        char a = s[s.size() - slen + i];
        char b = suf[i];
        if (a >= 'A' && a <= 'Z') a += 'a' - 'A';
        if (b >= 'A' && b <= 'Z') b += 'a' - 'A';
        if (a != b) return false;
    }
    return true;
}

inline ImageRGB load_jpeg(const std::string& path) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open JPEG: " + path);

    jpeg_decompress_struct cinfo;
    jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, fp);
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    ImageRGB img;
    img.width = (int)cinfo.output_width;
    img.height = (int)cinfo.output_height;
    img.data.resize(size_t(img.width) * img.height * 3);

    int row_stride = img.width * 3;
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = img.data.data() + size_t(cinfo.output_scanline) * row_stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    fclose(fp);
    return img;
}

inline ImageRGB load_png(const std::string& path) {
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open PNG: " + path);

    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    if (!png) { fclose(fp); throw std::runtime_error("png_create_read_struct failed"); }
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, nullptr, nullptr); fclose(fp); throw std::runtime_error("png_create_info_struct failed"); }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        fclose(fp);
        throw std::runtime_error("libpng read error on " + path);
    }

    png_init_io(png, fp);
    png_read_info(png, info);

    int w = (int)png_get_image_width(png, info);
    int h = (int)png_get_image_height(png, info);
    png_byte color_type = png_get_color_type(png, info);
    png_byte bit_depth = png_get_bit_depth(png, info);

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (color_type & PNG_COLOR_MASK_ALPHA) {
        png_color_16 bg = {0, 255, 255, 255, 255};
        png_set_background(png, &bg, PNG_BACKGROUND_GAMMA_SCREEN, 0, 1.0);
        png_set_strip_alpha(png);
    }
    png_read_update_info(png, info);

    ImageRGB img;
    img.width = w;
    img.height = h;
    img.data.resize(size_t(w) * h * 3);
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = img.data.data() + size_t(y) * w * 3;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    fclose(fp);
    return img;
}

inline ImageRGB load_image(const std::string& path) {
    // Detect by magic bytes first, fallback to extension
    FILE* fp = fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open image: " + path);
    uint8_t sig[8] = {0};
    size_t n = fread(sig, 1, 8, fp);
    fclose(fp);
    if (n >= 4 && sig[0] == 0x89 && sig[1] == 'P' && sig[2] == 'N' && sig[3] == 'G')
        return load_png(path);
    if (n >= 2 && sig[0] == 0xFF && sig[1] == 0xD8)
        return load_jpeg(path);
    if (ends_with_ci(path, ".png")) return load_png(path);
    return load_jpeg(path);
}

inline void save_png(const std::string& path, const ImageRGB& img) {
    FILE* fp = fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Cannot write PNG: " + path);
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        throw std::runtime_error("libpng write error on " + path);
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, img.width, img.height, 8, PNG_COLOR_TYPE_RGB,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);
    std::vector<png_bytep> rows(img.height);
    for (int y = 0; y < img.height; ++y)
        rows[y] = const_cast<png_bytep>(img.data.data() + size_t(y) * img.width * 3);
    png_write_image(png, rows.data());
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
}

// Pillow-compatible separable antialiased Keys bicubic (a = -0.5)
inline float pil_bicubic_filter(float x) {
    constexpr float a = -0.5f;
    if (x < 0.0f) x = -x;
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

inline ImageRGB resize_bicubic_pil(const ImageRGB& src, int dst_w, int dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src;

    auto build_coeffs = [](int in_size, int out_size,
                           std::vector<int>& bounds_min,
                           std::vector<int>& bounds_cnt,
                           std::vector<float>& coeffs,
                           int& ksize) {
        float scale = float(in_size) / float(out_size);
        float filterscale = std::max(scale, 1.0f);
        float support = 2.0f * filterscale;
        ksize = (int)ceilf(support) * 2 + 1;
        bounds_min.resize(out_size);
        bounds_cnt.resize(out_size);
        coeffs.assign(size_t(out_size) * ksize, 0.0f);
        float inv_fscale = 1.0f / filterscale;

        for (int xx = 0; xx < out_size; ++xx) {
            float center = (xx + 0.5f) * scale;
            int xmin = std::max(0, (int)floorf(center - support + 0.5f));
            int xmax = std::min(in_size, (int)floorf(center + support + 0.5f));
            int cnt = xmax - xmin;
            bounds_min[xx] = xmin;
            bounds_cnt[xx] = cnt;
            float* c = coeffs.data() + size_t(xx) * ksize;
            float ww = 0.0f;
            for (int x = 0; x < cnt; ++x) {
                float w = pil_bicubic_filter((x + xmin - center + 0.5f) * inv_fscale);
                c[x] = w;
                ww += w;
            }
            if (ww != 0.0f) {
                float inv = 1.0f / ww;
                for (int x = 0; x < cnt; ++x) c[x] *= inv;
            }
        }
    };

    // Horizontal pass -> float buffer [src.height, dst_w, 3]
    std::vector<int> hmin, hcnt;
    std::vector<float> hcoef;
    int hksize = 0;
    build_coeffs(src.width, dst_w, hmin, hcnt, hcoef, hksize);

    std::vector<float> tmp(size_t(src.height) * dst_w * 3);
    for (int y = 0; y < src.height; ++y) {
        const uint8_t* srow = src.data.data() + size_t(y) * src.width * 3;
        float* drow = tmp.data() + size_t(y) * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            int xmin = hmin[x], cnt = hcnt[x];
            const float* c = hcoef.data() + size_t(x) * hksize;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                float w = c[i];
                const uint8_t* p = srow + size_t(xmin + i) * 3;
                r += p[0] * w;
                g += p[1] * w;
                b += p[2] * w;
            }
            drow[x * 3 + 0] = r;
            drow[x * 3 + 1] = g;
            drow[x * 3 + 2] = b;
        }
    }

    // Vertical pass -> ImageRGB [dst_h, dst_w, 3]
    std::vector<int> vmin, vcnt;
    std::vector<float> vcoef;
    int vksize = 0;
    build_coeffs(src.height, dst_h, vmin, vcnt, vcoef, vksize);

    ImageRGB dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.data.resize(size_t(dst_w) * dst_h * 3);
    for (int y = 0; y < dst_h; ++y) {
        int ymin = vmin[y], cnt = vcnt[y];
        const float* c = vcoef.data() + size_t(y) * vksize;
        uint8_t* drow = dst.data.data() + size_t(y) * dst_w * 3;
        for (int x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                float w = c[i];
                const float* p = tmp.data() + (size_t(ymin + i) * dst_w + x) * 3;
                r += p[0] * w;
                g += p[1] * w;
                b += p[2] * w;
            }
            auto clamp_u8 = [](float v) -> uint8_t {
                int iv = (int)lrintf(v);
                return (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
            };
            drow[x * 3 + 0] = clamp_u8(r);
            drow[x * 3 + 1] = clamp_u8(g);
            drow[x * 3 + 2] = clamp_u8(b);
        }
    }
    return dst;
}

inline ImageRGB crop_image(const ImageRGB& src, int x0, int y0, int cw, int ch) {
    ImageRGB out;
    out.width = cw;
    out.height = ch;
    out.data.resize(size_t(cw) * ch * 3);
    for (int y = 0; y < ch; ++y) {
        int sy = std::min(std::max(y0 + y, 0), src.height - 1);
        const uint8_t* srow = src.data.data() + (size_t(sy) * src.width + x0) * 3;
        uint8_t* drow = out.data.data() + size_t(y) * cw * 3;
        memcpy(drow, srow, size_t(cw) * 3);
    }
    return out;
}

struct PatchifiedImage {
    int grid_h = 0; // H / 14
    int grid_w = 0; // W / 14
    int resized_w = 0;
    int resized_h = 0;
    int num_patches = 0;    // grid_h * grid_w
    int num_img_tokens = 0; // (grid_h/2) * (grid_w/2)
    // Shape [num_patches, 3 * 14 * 14 = 588] normalized to [-1, 1]
    std::vector<float> patches;
};

// Exact match to LocateAnythingImageProcessor._preprocess
inline PatchifiedImage preprocess_locateanything(const ImageRGB& src, int in_token_limit = 4096) {
    constexpr int PATCH = 14;
    constexpr int MERGE = 2;
    constexpr int STRIDE = PATCH * MERGE; // 28

    ImageRGB cur = src;
    int w = cur.width, h = cur.height;
    int cur_patches = (w / PATCH) * (h / PATCH);
    if (cur_patches > in_token_limit) {
        double scale = sqrt(double(in_token_limit) / double(cur_patches));
        int new_w = std::max(1, (int)(w * scale));
        int new_h = std::max(1, (int)(h * scale));
        cur = resize_bicubic_pil(cur, new_w, new_h);
    }

    int target_w = ((cur.width + STRIDE - 1) / STRIDE) * STRIDE;
    int target_h = ((cur.height + STRIDE - 1) / STRIDE) * STRIDE;
    if (target_w != cur.width || target_h != cur.height) {
        cur = resize_bicubic_pil(cur, target_w, target_h);
    }

    PatchifiedImage out;
    out.resized_w = cur.width;
    out.resized_h = cur.height;
    out.grid_h = cur.height / PATCH;
    out.grid_w = cur.width / PATCH;
    out.num_patches = out.grid_h * out.grid_w;
    out.num_img_tokens = (out.grid_h / MERGE) * (out.grid_w / MERGE);
    out.patches.resize(size_t(out.num_patches) * 3 * PATCH * PATCH);

    // Layout: [gh, gw, C=3, ph=14, pw=14] matching image.reshape(C, gh, 14, gw, 14).permute(1, 3, 0, 2, 4)
    constexpr float INV_127_5 = 1.0f / 127.5f;
    for (int gy = 0; gy < out.grid_h; ++gy) {
        for (int gx = 0; gx < out.grid_w; ++gx) {
            float* dst = out.patches.data() + size_t(gy * out.grid_w + gx) * (3 * PATCH * PATCH);
            for (int py = 0; py < PATCH; ++py) {
                int sy = gy * PATCH + py;
                const uint8_t* srow = cur.data.data() + (size_t(sy) * cur.width + gx * PATCH) * 3;
                for (int px = 0; px < PATCH; ++px) {
                    dst[(0 * PATCH + py) * PATCH + px] = float(srow[px * 3 + 0]) * INV_127_5 - 1.0f;
                    dst[(1 * PATCH + py) * PATCH + px] = float(srow[px * 3 + 1]) * INV_127_5 - 1.0f;
                    dst[(2 * PATCH + py) * PATCH + px] = float(srow[px * 3 + 2]) * INV_127_5 - 1.0f;
                }
            }
        }
    }
    return out;
}

// =========================================================================
// Simple crisp drawing primitives (boxes, points, 5x7 ASCII labels)
// =========================================================================
struct BBox {
    std::string label;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0; // normalized [0, 1000]
    bool is_point = false;
};

inline void blend_pixel(ImageRGB& img, int x, int y, uint8_t r, uint8_t g, uint8_t b, float alpha) {
    if (x < 0 || x >= img.width || y < 0 || y >= img.height) return;
    uint8_t* p = &img.data[(size_t(y) * img.width + x) * 3];
    p[0] = (uint8_t)std::min(255.0f, p[0] * (1.0f - alpha) + r * alpha);
    p[1] = (uint8_t)std::min(255.0f, p[1] * (1.0f - alpha) + g * alpha);
    p[2] = (uint8_t)std::min(255.0f, p[2] * (1.0f - alpha) + b * alpha);
}

inline void draw_rect(ImageRGB& img, int x1, int y1, int x2, int y2,
                      uint8_t r, uint8_t g, uint8_t b, int thickness = 2, float fill_alpha = 0.12f) {
    x1 = std::max(0, std::min(img.width - 1, x1));
    x2 = std::max(0, std::min(img.width - 1, x2));
    y1 = std::max(0, std::min(img.height - 1, y1));
    y2 = std::max(0, std::min(img.height - 1, y2));
    if (x2 < x1) std::swap(x1, x2);
    if (y2 < y1) std::swap(y1, y2);

    if (fill_alpha > 0.0f) {
        for (int y = y1; y <= y2; ++y)
            for (int x = x1; x <= x2; ++x)
                blend_pixel(img, x, y, r, g, b, fill_alpha);
    }
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            blend_pixel(img, x, y1 + t, r, g, b, 1.0f);
            blend_pixel(img, x, y2 - t, r, g, b, 1.0f);
        }
        for (int y = y1; y <= y2; ++y) {
            blend_pixel(img, x1 + t, y, r, g, b, 1.0f);
            blend_pixel(img, x2 - t, y, r, g, b, 1.0f);
        }
    }
}

inline void draw_point(ImageRGB& img, int cx, int cy, uint8_t r, uint8_t g, uint8_t b, int rad = 7) {
    for (int dy = -rad - 2; dy <= rad + 2; ++dy) {
        for (int dx = -rad - 2; dx <= rad + 2; ++dx) {
            int d2 = dx * dx + dy * dy;
            if (d2 <= rad * rad) blend_pixel(img, cx + dx, cy + dy, r, g, b, 0.95f);
            else if (d2 <= (rad + 2) * (rad + 2)) blend_pixel(img, cx + dx, cy + dy, 255, 255, 255, 0.95f);
        }
    }
}

inline void draw_annotations(ImageRGB& img, const std::vector<BBox>& boxes) {
    static const uint8_t palette[][3] = {
        {0, 229, 255},   // cyan
        {255, 107, 107}, // coral
        {81, 250, 123},  // green
        {255, 212, 59},  // gold
        {189, 147, 249}, // purple
        {255, 146, 43},  // orange
        {255, 121, 198}, // pink
        {116, 192, 252}, // sky
    };
    int thick = std::max(2, std::min(img.width, img.height) / 300);
    for (size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        const uint8_t* c = palette[i % 8];
        if (b.is_point) {
            int px = (int)lrintf(b.x1 * img.width / 1000.0f);
            int py = (int)lrintf(b.y1 * img.height / 1000.0f);
            draw_point(img, px, py, c[0], c[1], c[2], std::max(6, thick * 3));
        } else {
            int px1 = (int)lrintf(b.x1 * img.width / 1000.0f);
            int py1 = (int)lrintf(b.y1 * img.height / 1000.0f);
            int px2 = (int)lrintf(b.x2 * img.width / 1000.0f);
            int py2 = (int)lrintf(b.y2 * img.height / 1000.0f);
            draw_rect(img, px1, py1, px2, py2, c[0], c[1], c[2], thick, 0.12f);
        }
    }
}

} // namespace imgio
