#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/videoio/videoio.hpp>

#include "System.h"

namespace {

bool ExtractCaptureTsNs(const std::string& line, long long& out_ts) {
    const std::string key = "\"capture_ts_ns\"";
    size_t pos = line.find(key);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + key.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < line.size() && (std::isspace(static_cast<unsigned char>(line[pos])) != 0)) {
        ++pos;
    }
    if (pos >= line.size() || !std::isdigit(static_cast<unsigned char>(line[pos]))) {
        return false;
    }
    try {
        out_ts = std::stoll(line.substr(pos));
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<long long> LoadSidecarTimestamps(const std::string& jsonl_path) {
    std::vector<long long> ts;
    std::ifstream in(jsonl_path);
    std::string line;
    while (std::getline(in, line)) {
        long long val = 0;
        if (ExtractCaptureTsNs(line, val)) {
            ts.push_back(val);
        }
    }
    return ts;
}

std::string MapTrackingState(int state) {
    // ORB_SLAM3::Tracking::eTrackingState:
    // -1 SYSTEM_NOT_READY, 0 NO_IMAGES_YET, 1 NOT_INITIALIZED, 2 OK, 3 RECENTLY_LOST, 4 LOST, 5 OK_KLT
    if (state == 2 || state == 5) return "OK";
    if (state <= 1) return "INIT";
    return "LOST";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: mono_stream_runner <ORBvoc.txt> <camera.yaml>\n";
        return 1;
    }

    const std::string vocab_path = argv[1];
    const std::string settings_path = argv[2];

    int target_w = 0;
    int target_h = 0;
    {
        cv::FileStorage fs(settings_path, cv::FileStorage::READ);
        if (fs.isOpened()) {
            target_w = static_cast<int>(fs["Camera.width"]);
            target_h = static_cast<int>(fs["Camera.height"]);
        }
    }

    ORB_SLAM3::System slam(vocab_path, settings_path, ORB_SLAM3::System::MONOCULAR, false);

    std::cout << "@@READY\n" << std::flush;

    bool has_ref_ts = false;
    long long ref_ts_ns = 0;
    double last_ts_sec = -1.0;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            break;
        }
        if (cmd != "CHUNK") {
            std::cout << "@@ERROR Unknown command: " << cmd << "\n" << std::flush;
            continue;
        }

        std::string mp4_path;
        std::string jsonl_path;
        int stride = 1;
        iss >> mp4_path >> jsonl_path >> stride;
        stride = std::max(1, stride);

        std::vector<long long> ts_list = LoadSidecarTimestamps(jsonl_path);
        cv::VideoCapture cap(mp4_path);
        if (!cap.isOpened() || ts_list.empty()) {
            std::cout << "@@END_CHUNK\n" << std::flush;
            continue;
        }

        cv::Mat frame;
        cv::Mat gray;
        size_t idx = 0;
        std::cout << std::fixed << std::setprecision(4);

        while (idx < ts_list.size() && cap.read(frame)) {
            if (frame.empty()) {
                ++idx;
                continue;
            }
            if ((static_cast<int>(idx) % stride) != 0 && idx + 1 != ts_list.size()) {
                ++idx;
                continue;
            }

            long long ts_ns = ts_list[idx];
            if (!has_ref_ts) {
                ref_ts_ns = ts_ns;
                has_ref_ts = true;
            }
            double ts_sec = static_cast<double>(ts_ns - ref_ts_ns) * 1e-9;
            if (ts_sec <= last_ts_sec) {
                ts_sec = last_ts_sec + 0.001;
            }
            last_ts_sec = ts_sec;

            if (frame.channels() == 3) {
                cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            } else if (frame.channels() == 4) {
                cv::cvtColor(frame, gray, cv::COLOR_BGRA2GRAY);
            } else {
                gray = frame;
            }
            if (target_w > 0 && target_h > 0 && (gray.cols != target_w || gray.rows != target_h)) {
                cv::resize(gray, gray, cv::Size(target_w, target_h), 0, 0, cv::INTER_AREA);
            }

            Sophus::SE3f tcw = slam.TrackMonocular(gray, ts_sec);
            int raw_state = slam.GetTrackingState();
            std::string state_str = MapTrackingState(raw_state);

            float tx = 0.0f, ty = 0.0f, tz = 0.0f;
            if (raw_state == 2 || raw_state == 5) {
                Eigen::Vector3f pos = tcw.inverse().translation();
                tx = pos.x();
                ty = pos.y();
                tz = pos.z();
            }

            std::cout << "@@POSE " << ts_ns << " " << tx << " " << ty << " " << tz << " "
                      << state_str << "\n";
            ++idx;
        }

        cap.release();
        std::cout << "@@END_CHUNK\n" << std::flush;
    }

    slam.Shutdown();
    return 0;
}
