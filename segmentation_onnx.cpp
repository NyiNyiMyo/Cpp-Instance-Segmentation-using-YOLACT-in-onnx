#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <random>
#include <numeric>
#include <iomanip>
#include <sstream>
#include <map>
#include <algorithm>

namespace fs = std::filesystem;

// ------------------------
// NMS -> returns indices (relative to input arrays)
// ------------------------
std::vector<int> nms_indices(const std::vector<std::vector<float>>& boxes,
    const std::vector<float>& scores,
    float iou_thresh = 0.4f,
    int top_k = 200)
{
    int n = (int)boxes.size();
    if (n == 0) return {};
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; }); // descending

    std::vector<int> keep;
    std::vector<bool> removed(n, false);

    for (size_t oi = 0; oi < order.size(); ++oi) {
        int i = order[oi];
        if (removed[i]) continue;
        keep.push_back(i);
        if ((int)keep.size() >= top_k) break;

        float x1 = boxes[i][0], y1 = boxes[i][1], x2 = boxes[i][2], y2 = boxes[i][3];
        float area1 = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);

        for (size_t oj = oi + 1; oj < order.size(); ++oj) {
            int j = order[oj];
            if (removed[j]) continue;
            float xx1 = std::max(x1, boxes[j][0]);
            float yy1 = std::max(y1, boxes[j][1]);
            float xx2 = std::min(x2, boxes[j][2]);
            float yy2 = std::min(y2, boxes[j][3]);
            float w = std::max(0.0f, xx2 - xx1);
            float h = std::max(0.0f, yy2 - yy1);
            float inter = w * h;
            float area2 = std::max(0.0f, boxes[j][2] - boxes[j][0]) * std::max(0.0f, boxes[j][3] - boxes[j][1]);
            float iou = inter / (area1 + area2 - inter + 1e-6f);
            if (iou > iou_thresh) removed[j] = true;
        }
    }
    return keep;
}

// ------------------------
// Detection struct
// ------------------------
struct Detection {
    std::vector<float> box;
    int cls;
    float conf;
    std::vector<float> coeff;
};

std::vector<Detection> filterDetections(
    const std::vector<std::vector<float>>& boxes,
    const std::vector<int>& class_ids,
    const std::vector<float>& confs,
    const std::vector<std::vector<float>>& coeffs,
    float conf_thresh)
{
    std::vector<Detection> filtered;
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (confs[i] >= conf_thresh)
            filtered.push_back({ boxes[i], class_ids[i], confs[i], coeffs[i] });
    }
    return filtered;
}

// ------------------------
// Decode boxes (SSD style)
// ------------------------
std::vector<std::vector<float>> decodeBoxes(
    const std::vector<std::vector<float>>& loc,
    const std::vector<std::vector<float>>& priors,
    const std::pair<float, float>& variances,
    int W, int H)
{
    std::vector<std::vector<float>> decoded;
    decoded.reserve(loc.size());
    for (size_t i = 0; i < loc.size(); ++i) {
        float cx = priors[i][0] + loc[i][0] * variances.first * priors[i][2];
        float cy = priors[i][1] + loc[i][1] * variances.first * priors[i][3];
        float w = priors[i][2] * std::exp(loc[i][2] * variances.second);
        float h = priors[i][3] * std::exp(loc[i][3] * variances.second);

        float x1 = (cx - w / 2.0f) * W;
        float y1 = (cy - h / 2.0f) * H;
        float x2 = (cx + w / 2.0f) * W;
        float y2 = (cy + h / 2.0f) * H;

        decoded.push_back({ x1, y1, x2, y2 });
    }
    return decoded;
}

// ------------------------
// Main
// ------------------------
int main() {
    try {
        cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "YOLACT");
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);

        const wchar_t* model_path = L"yolact_550x550_opt.onnx";
        Ort::Session session(env, model_path, session_options);
        Ort::AllocatorWithDefaultOptions allocator;

        // -----------------------------
        // Classes names (COCO, 80 classes)
        // -----------------------------
        std::vector<std::string> classes = {
            "person","bicycle","car","motorbike","aeroplane","bus","train","truck",
            "boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
            "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella",
            "handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
            "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle",
            "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich",
            "orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
            "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote",
            "keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book",
            "clock","vase","scissors","teddy bear","hair drier","toothbrush"
        };
        const int NUM_CLASSES = (int)classes.size(); // 80

        // -----------------------------
        // Load images
        // -----------------------------
        std::vector<std::string> all_images;
        for (const auto& entry : fs::directory_iterator("human-tests"))
            if (entry.is_regular_file()) all_images.push_back(entry.path().string());
        if (all_images.empty()) { std::cerr << "No images found\n"; return -1; }

        std::shuffle(all_images.begin(), all_images.end(), std::mt19937{ std::random_device{}() });
        if (all_images.size() > 8) all_images.resize(8);

        Ort::AllocatedStringPtr input_name_ptr = session.GetInputNameAllocated(0, allocator);
        const char* input_name = input_name_ptr.get();

        std::vector<Ort::AllocatedStringPtr> output_name_ptrs;
        std::vector<const char*> output_names;
        size_t num_outputs = session.GetOutputCount();
        for (size_t i = 0; i < num_outputs; ++i) {
            Ort::AllocatedStringPtr oname = session.GetOutputNameAllocated(i, allocator);
            output_names.push_back(oname.get());
            output_name_ptrs.push_back(std::move(oname));
        }

        const int input_size = 550;
        const float conf_thresh = 0.4f;
        const float mask_thresh = 0.4f;
        const std::pair<float, float> variances = { 0.1f, 0.2f };

        // prepare colors for 80 classes
        std::vector<cv::Scalar> colors(NUM_CLASSES);
        std::mt19937 rng(0);
        for (int i = 0; i < NUM_CLASSES; ++i)
            colors[i] = cv::Scalar(rng() % 256, rng() % 256, rng() % 256);

        std::vector<cv::Mat> vis_images;

        for (const auto& image_path : all_images) {
            cv::Mat img = cv::imread(image_path);
            if (img.empty()) continue;

            cv::Mat img_resized;
            cv::resize(img, img_resized, cv::Size(input_size, input_size));
            img_resized.convertTo(img_resized, CV_32F, 1.0f / 255.0f);

            // HWC -> CHW (channel-major)
            std::vector<float> input_tensor_values(input_size * input_size * 3);
            int hw = input_size * input_size;
            for (int y = 0; y < input_size; ++y) {
                for (int x = 0; x < input_size; ++x) {
                    cv::Vec3f px = img_resized.at<cv::Vec3f>(y, x); // B,G,R floats
                    // index = c*H*W + y*W + x
                    input_tensor_values[0 * hw + y * input_size + x] = px[2]; // R
                    input_tensor_values[1 * hw + y * input_size + x] = px[1]; // G
                    input_tensor_values[2 * hw + y * input_size + x] = px[0]; // B
                }
            }

            std::vector<int64_t> input_dims = { 1, 3, input_size, input_size };
            Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(mem_info, input_tensor_values.data(),
                input_tensor_values.size(), input_dims.data(), input_dims.size());

            auto output_tensors = session.Run(Ort::RunOptions{ nullptr }, &input_name, &input_tensor, 1,
                output_names.data(), output_names.size());

            // Outputs: (1, N, 4), (1, N, 81), (1, N, 32), (N, 4), (1, proto_h, proto_w, mask_dim)
            float* loc_data = output_tensors[0].GetTensorMutableData<float>();
            float* conf_data = output_tensors[1].GetTensorMutableData<float>();
            float* coeff_data = output_tensors[2].GetTensorMutableData<float>();
            float* priors_data = output_tensors[3].GetTensorMutableData<float>();
            float* proto_data = output_tensors[4].GetTensorMutableData<float>();

            const int num_priors = 19248;
            const int num_class = 81; // includes background
            const int mask_dim = 32;
            const int proto_h = 138, proto_w = 138;

            // Fill loc/conf/coeff/prior arrays
            std::vector<std::vector<float>> loc(num_priors, std::vector<float>(4));
            std::vector<std::vector<float>> conf(num_priors, std::vector<float>(num_class));
            std::vector<std::vector<float>> coeff(num_priors, std::vector<float>(mask_dim));
            std::vector<std::vector<float>> priors(num_priors, std::vector<float>(4));

            for (int i = 0; i < num_priors; ++i) {
                loc[i] = { loc_data[i * 4], loc_data[i * 4 + 1], loc_data[i * 4 + 2], loc_data[i * 4 + 3] };
                for (int c = 0; c < num_class; ++c) conf[i][c] = conf_data[i * num_class + c];
                for (int m = 0; m < mask_dim; ++m) coeff[i][m] = coeff_data[i * mask_dim + m];
                priors[i] = { priors_data[i * 4], priors_data[i * 4 + 1], priors_data[i * 4 + 2], priors_data[i * 4 + 3] };
            }

            // decode boxes (in network coordinates)
            std::vector<std::vector<float>> boxes = decodeBoxes(loc, priors, variances, input_size, input_size);

            // class ids & confidences (drop background at index 0)
            std::vector<int> class_ids;
            std::vector<float> confs_out;
            class_ids.reserve(num_priors);
            confs_out.reserve(num_priors);
            for (int i = 0; i < num_priors; ++i) {
                // find argmax over conf[i][1:]
                auto it_begin = conf[i].begin() + 1;
                auto it_end = conf[i].end();
                auto it_max = std::max_element(it_begin, it_end);
                int cls_id = (int)std::distance(it_begin, it_max); // 0..79
                float score = *it_max;
                class_ids.push_back(cls_id);
                confs_out.push_back(score);
            }

            // filter by conf_thresh
            auto filtered_dets = filterDetections(boxes, class_ids, confs_out, coeff, conf_thresh);

            // group by class and perform NMS, keeping correct coeff mapping
            std::vector<std::vector<float>> final_boxes;
            std::vector<float> final_scores;
            std::vector<int> final_classes;
            std::vector<std::vector<float>> final_coeffs;

            // build map class -> indices into filtered_dets
            std::map<int, std::vector<int>> cls_map;
            for (size_t i = 0; i < filtered_dets.size(); ++i) cls_map[filtered_dets[i].cls].push_back((int)i);

            for (auto& kv : cls_map) {
                int class_id = kv.first;
                const std::vector<int>& idxs = kv.second;

                // build per-class vectors
                std::vector<std::vector<float>> cls_boxes;
                std::vector<float> cls_scores;
                std::vector<std::vector<float>> cls_coeffs;
                cls_boxes.reserve(idxs.size());
                cls_scores.reserve(idxs.size());
                cls_coeffs.reserve(idxs.size());
                for (int local_index : idxs) {
                    cls_boxes.push_back(filtered_dets[local_index].box);
                    cls_scores.push_back(filtered_dets[local_index].conf);
                    cls_coeffs.push_back(filtered_dets[local_index].coeff);
                }

                // perform nms returning relative indices into cls_boxes
                std::vector<int> keep = nms_indices(cls_boxes, cls_scores, 0.4f, 100);
                for (int rel_idx : keep) {
                    final_boxes.push_back(cls_boxes[rel_idx]);
                    final_scores.push_back(cls_scores[rel_idx]);
                    final_classes.push_back(class_id);
                    final_coeffs.push_back(cls_coeffs[rel_idx]); // correct mapping
                }
            }

            // -----------------------------
            // Masks + draw (fixed)
            // -----------------------------
            // proto: (1, proto_h, proto_w, mask_dim) -> proto_data in NHWC layout
            // Build proto2 as (proto_h * proto_w, mask_dim) row-major
            cv::Mat proto2(proto_h * proto_w, mask_dim, CV_32F, proto_data); // no copy, shares proto_data pointer

            cv::Mat img_out = img.clone();

            // precalc scales (network->original)
            float x_scale = (float)img.cols / (float)input_size;
            float y_scale = (float)img.rows / (float)input_size;

            for (size_t i = 0; i < final_boxes.size(); ++i) {
                // coeff column vector (32 x 1)
                cv::Mat coeff_col(mask_dim, 1, CV_32F, const_cast<float*>(final_coeffs[i].data()));
                // multiply: (H*W x 32) * (32 x 1) -> (H*W x 1)
                cv::Mat mask_flat = proto2 * coeff_col; // size (H*W, 1)
                cv::Mat mask = mask_flat.reshape(1, proto_h); // (proto_h, proto_w), CV_32F

                // sigmoid
                cv::Mat mask_exp;
                cv::exp(-mask, mask_exp);
                cv::Mat mask_sigmoid = 1.0 / (1.0 + mask_exp); // CV_32F in [0,1]

                // upsample to network input size (550x550) using INTER_LINEAR (same as Python)
                cv::Mat mask_up;
                cv::resize(mask_sigmoid, mask_up, cv::Size(input_size, input_size), 0, 0, cv::INTER_LINEAR);

                // threshold -> binary float mask (0.0 or 1.0)
                cv::Mat mask_bin;
                cv::threshold(mask_up, mask_bin, mask_thresh, 1.0, cv::THRESH_BINARY); // CV_32F values 0 or 1

                // Create network-sized uchar mask and copy cropped region
                // final_boxes are in network coords already
                const std::vector<float>& b = final_boxes[i];
                int bx1 = std::max(0, (int)std::floor(b[0]));
                int by1 = std::max(0, (int)std::floor(b[1]));
                int bx2 = std::min(input_size - 1, (int)std::ceil(b[2]));
                int by2 = std::min(input_size - 1, (int)std::ceil(b[3]));

                cv::Mat inst_net = cv::Mat::zeros(input_size, input_size, CV_8U);
                if (bx2 > bx1 && by2 > by1) {
                    // cv::Mat region from mask_bin is CV_32F, convert to 8U 0/255
                    cv::Mat crop_f = mask_bin(cv::Rect(bx1, by1, bx2 - bx1, by2 - by1));
                    cv::Mat crop_u8;
                    crop_f.convertTo(crop_u8, CV_8U, 255.0);
                    crop_u8.copyTo(inst_net(cv::Rect(bx1, by1, bx2 - bx1, by2 - by1)));
                }

                // Resize instance mask to original image size (nearest)
                cv::Mat inst_orig;
                cv::resize(inst_net, inst_orig, cv::Size(img.cols, img.rows), 0, 0, cv::INTER_NEAREST); // CV_8U

                // Color blending: apply alpha only on masked pixels
                float alpha = 0.8f;
                cv::Vec3b color_bgr = cv::Vec3b((uchar)colors[final_classes[i]][0],
                    (uchar)colors[final_classes[i]][1],
                    (uchar)colors[final_classes[i]][2]);

                // Fast blending by using masks
                cv::Mat mask_bool;
                cv::threshold(inst_orig, mask_bool, 128, 255, cv::THRESH_BINARY); // 0/255 uchar

                // convert to float for arithmetic
                cv::Mat img_out_f;
                img_out.convertTo(img_out_f, CV_32FC3);

                cv::Mat color_mat(img.rows, img.cols, CV_32FC3, cv::Scalar(color_bgr[0], color_bgr[1], color_bgr[2]));
                // alpha mask 3channel float in [0,1]
                cv::Mat alpha_mask;
                mask_bool.convertTo(alpha_mask, CV_32FC1, 1.0 / 255.0);
                cv::Mat alpha_mask_3c;
                cv::cvtColor(alpha_mask, alpha_mask_3c, cv::COLOR_GRAY2BGR);

                // blended = img*(1 - alpha*mask) + color*(alpha*mask)
                cv::Mat blended = img_out_f.mul(1.0f - alpha * alpha_mask_3c) + color_mat.mul(alpha * alpha_mask_3c);
                blended.convertTo(img_out, CV_8UC3);

                // draw bbox scaled to original image size
                int ox1 = std::max(0, (int)std::floor(bx1 * x_scale));
                int oy1 = std::max(0, (int)std::floor(by1 * y_scale));
                int ox2 = std::min(img.cols - 1, (int)std::ceil(bx2 * x_scale));
                int oy2 = std::min(img.rows - 1, (int)std::ceil(by2 * y_scale));

                cv::rectangle(img_out, cv::Point(ox1, oy1), cv::Point(ox2, oy2), cv::Scalar(0, 255, 255), 3);
                std::stringstream ss;
                ss << classes[final_classes[i]] << " " << std::fixed << std::setprecision(2) << final_scores[i];
                cv::putText(img_out, ss.str(), cv::Point(ox1, std::max(15, oy1 - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 0), 3);
            }

            vis_images.push_back(img_out);
        }

        // -----------------------------
        // Display grid
        // -----------------------------
        if (!vis_images.empty()) {
            int rows = 2, cols = 4;
            int cell_w = 256, cell_h = 256;
            cv::Mat grid(rows * cell_h, cols * cell_w, vis_images[0].type(), cv::Scalar(0, 0, 0));

            for (size_t i = 0; i < vis_images.size(); ++i) {
                int r = i / cols;
                int c = i % cols;
                cv::Mat img = vis_images[i];
                float scale = std::min((float)cell_w / img.cols, (float)cell_h / img.rows);
                int new_w = (int)(img.cols * scale);
                int new_h = (int)(img.rows * scale);
                cv::Mat canvas(cell_h, cell_w, img.type(), cv::Scalar(0, 0, 0));
                int offset_x = (cell_w - new_w) / 2;
                int offset_y = (cell_h - new_h) / 2;
                cv::Mat resized;
                cv::resize(img, resized, cv::Size(new_w, new_h));
                resized.copyTo(canvas(cv::Rect(offset_x, offset_y, new_w, new_h)));
                canvas.copyTo(grid(cv::Rect(c * cell_w, r * cell_h, cell_w, cell_h)));
            }

            cv::namedWindow("YOLACT ONNX Grid", cv::WINDOW_AUTOSIZE);
            cv::imshow("YOLACT ONNX Grid", grid);
            cv::waitKey(0);
            cv::destroyAllWindows();
        }
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
