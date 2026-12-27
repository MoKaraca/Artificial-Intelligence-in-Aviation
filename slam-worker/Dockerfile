# Multi-stage Dockerfile compiling real headless C++ ORB-SLAM3 + Pangolin v0.6
# Uses make -j2 to keep compile peak RAM well within TrueNAS memory/ARC headroom.

FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    libboost-serialization-dev \
    libegl1-mesa-dev \
    libeigen3-dev \
    libgl1-mesa-dev \
    libglew-dev \
    libopencv-dev \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 1. Build Pangolin v0.6 (required header/library by ORB-SLAM3)
WORKDIR /opt
RUN git clone --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin && \
    mkdir -p /opt/Pangolin/build && cd /opt/Pangolin/build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF && \
    make -j2 && make install && ldconfig

# 2. Clone & build UZ-SLAMLab/ORB_SLAM3 (headless libraries + Vocabulary)
RUN git clone --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git /opt/ORB_SLAM3 && \
    sed -i 's/c++11/c++14/g; s/++11/++14/g' /opt/ORB_SLAM3/CMakeLists.txt \
        /opt/ORB_SLAM3/Thirdparty/DBoW2/CMakeLists.txt \
        /opt/ORB_SLAM3/Thirdparty/g2o/CMakeLists.txt && \
    sed -i 's/find_package(OpenCV 4.4)/find_package(OpenCV 4)/g' /opt/ORB_SLAM3/CMakeLists.txt && \
    chmod +x /opt/ORB_SLAM3/build.sh && \
    cd /opt/ORB_SLAM3/Thirdparty/DBoW2 && mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2 && \
    cd /opt/ORB_SLAM3/Thirdparty/g2o && mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2 && \
    cd /opt/ORB_SLAM3/Thirdparty/Sophus && mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2 && \
    cd /opt/ORB_SLAM3/Vocabulary && tar -xf ORBvoc.txt.tar.gz && \
    cd /opt/ORB_SLAM3 && mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2

# 3. Build persistent headless mono_stream_runner
COPY cpp /opt/mono_runner_src
RUN mkdir -p /opt/mono_runner_src/build && cd /opt/mono_runner_src/build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release && make -j2 && \
    mkdir -p /opt/orbslam3/lib && \
    cp /opt/mono_runner_src/build/mono_stream_runner /opt/orbslam3/mono_stream_runner && \
    cp /opt/ORB_SLAM3/Vocabulary/ORBvoc.txt /opt/orbslam3/ORBvoc.txt && \
    cp /opt/ORB_SLAM3/lib/libORB_SLAM3.so* /opt/orbslam3/lib/ && \
    cp /opt/ORB_SLAM3/Thirdparty/DBoW2/lib/libDBoW2.so* /opt/orbslam3/lib/ && \
    cp /opt/ORB_SLAM3/Thirdparty/g2o/lib/libg2o.so* /opt/orbslam3/lib/ && \
    cp -P /usr/local/lib/libpango*.so* /opt/orbslam3/lib/ || true


FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/opt/orbslam3/lib:/usr/local/lib \
    SLAM_ENGINE=orbslam3

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libboost-serialization1.74.0 \
    libegl1 \
    libgl1 \
    libglew2.2 \
    libglib2.0-0 \
    libopencv-calib3d4.5d \
    libopencv-core4.5d \
    libopencv-features2d4.5d \
    libopencv-highgui4.5d \
    libopencv-imgcodecs4.5d \
    libopencv-imgproc4.5d \
    libopencv-videoio4.5d \
    libopengl0 \
    libssl3 \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt

COPY --from=builder /opt/orbslam3 /opt/orbslam3
RUN ldconfig

COPY app ./app
COPY config ./config
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh /opt/orbslam3/mono_stream_runner

ENTRYPOINT ["/entrypoint.sh"]
