// 修复编译问题：定义必要的宏（必须在包含头文件之前）
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE  // 启用 usleep 等函数
#define _USE_MATH_DEFINES  // 启用 M_PI 等数学常量
#define _GNU_SOURCE  // 启用 alloca 函数

#include "audio_client.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>  // TCP_NODELAY
#include <arpa/inet.h>
#include <errno.h>
#include <signal.h>

#include <unistd.h>
#include <math.h>
#include <time.h>
#include <alloca.h>  // alloca 函数（ALSA 需要）
#include <alsa/asoundlib.h>

// 如果 M_PI 仍未定义，手动定义
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// =========================
// 循环队列实现
// =========================

// 队列项结构（存储数据大小和实际数据）
struct QueueItem {
    float *data;
    size_t size;
};

CircularQueue* circular_queue_create(size_t maxsize) {
    CircularQueue *queue = (CircularQueue*)malloc(sizeof(CircularQueue));
    if (!queue) return NULL;

    queue->capacity = maxsize;
    queue->items = (QueueItem*)malloc(maxsize * sizeof(QueueItem));
    if (!queue->items) {
        free(queue);
        return NULL;
    }

    // 为每个队列项分配数据缓冲区
    for (size_t i = 0; i < maxsize; i++) {
        queue->items[i].data = (float*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(float));
        queue->items[i].size = 0;
    }

    queue->size = 0;
    queue->head = 0;
    queue->tail = 0;
    pthread_mutex_init(&queue->mutex, NULL);
    pthread_cond_init(&queue->not_empty, NULL);
    pthread_cond_init(&queue->not_full, NULL);

    return queue;
}

void circular_queue_destroy(CircularQueue *queue) {
    if (!queue) return;

    if (queue->items) {
        for (size_t i = 0; i < queue->capacity; i++) {
            if (queue->items[i].data) {
                free(queue->items[i].data);
            }
        }
        free(queue->items);
    }

    pthread_mutex_destroy(&queue->mutex);
    pthread_cond_destroy(&queue->not_empty);
    pthread_cond_destroy(&queue->not_full);
    free(queue);
}

int circular_queue_put(CircularQueue *queue, const float *data, size_t size) {
    if (!queue || !data || size == 0 || size > MAX_AUDIO_CHUNK_SIZE) return -1;

    pthread_mutex_lock(&queue->mutex);

    // 如果队列已满，覆盖最旧的数据（循环队列特性）
    if (queue->size >= queue->capacity) {
        // 移除最旧的数据
        queue->head = (queue->head + 1) % queue->capacity;
        queue->size--;
    }

    // 存储数据
    QueueItem *item = &queue->items[queue->tail];
    memcpy(item->data, data, size * sizeof(float));
    item->size = size;

    queue->tail = (queue->tail + 1) % queue->capacity;
    queue->size++;

    pthread_cond_signal(&queue->not_empty);
    pthread_mutex_unlock(&queue->mutex);

    return 0;
}

int circular_queue_get(CircularQueue *queue, float *data, size_t *size, double timeout) {
    if (!queue || !data || !size) return -1;

    struct timespec ts;
    if (timeout > 0) {
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += (time_t)timeout;
        ts.tv_nsec += (long)((timeout - (int)timeout) * 1e9);
        if (ts.tv_nsec >= 1000000000) {
            ts.tv_sec++;
            ts.tv_nsec -= 1000000000;
        }
    }

    pthread_mutex_lock(&queue->mutex);

    while (queue->size == 0) {
        if (timeout > 0) {
            int ret = pthread_cond_timedwait(&queue->not_empty, &queue->mutex, &ts);
            if (ret == ETIMEDOUT) {
                pthread_mutex_unlock(&queue->mutex);
                return -1;  // 超时
            }
        } else {
            pthread_cond_wait(&queue->not_empty, &queue->mutex);
        }
    }

    // 获取数据
    QueueItem *item = &queue->items[queue->head];
    *size = item->size;
    memcpy(data, item->data, *size * sizeof(float));

    queue->head = (queue->head + 1) % queue->capacity;
    queue->size--;

    pthread_cond_signal(&queue->not_full);
    pthread_mutex_unlock(&queue->mutex);

    return 0;
}

size_t circular_queue_size(CircularQueue *queue) {
    if (!queue) return 0;

    pthread_mutex_lock(&queue->mutex);
    size_t size = queue->size;
    pthread_mutex_unlock(&queue->mutex);

    return size;
}

// =========================
// 工具函数
// =========================

int recv_exact(int sock, void *buf, size_t n) {
    size_t received = 0;
    char *ptr = (char*)buf;

    while (received < n) {
        // 优化：尝试一次接收更多数据（最多256KB），减少系统调用次数
        size_t remaining = n - received;
        size_t chunk_size = (remaining > 256 * 1024) ? 256 * 1024 : remaining;

        ssize_t ret = recv(sock, ptr + received, chunk_size, 0);
        if (ret <= 0) {
            return -1;  // 连接关闭或错误
        }
        received += ret;
    }

    return 0;
}

int send_exact(int sock, const void *buf, size_t n) {
    size_t sent = 0;
    const char *ptr = (const char*)buf;

    while (sent < n) {
        ssize_t ret = send(sock, ptr + sent, n - sent, 0);
        if (ret <= 0) {
            return -1;  // 连接关闭或错误
        }
        sent += ret;
    }

    return 0;
}

void encode_audio_float32_to_int16(const float *input, int16_t *output, size_t samples) {
    for (size_t i = 0; i < samples; i++) {
        float clipped = (input[i] < -1.0f) ? -1.0f : (input[i] > 1.0f) ? 1.0f : input[i];
        output[i] = (int16_t)(clipped * 32767.0f);
    }
}

void decode_audio_int16_to_float32(const int16_t *input, float *output, size_t samples) {
    for (size_t i = 0; i < samples; i++) {
        output[i] = (float)input[i] / 32767.0f;
    }
}

// =========================
// 音频客户端实现
// =========================

static void* sender_thread_func(void *arg) {
    AudioClient *client = (AudioClient*)arg;
    printf("✅ 发送线程已启动\n");
    client->sender_thread_started = true;

    // 连接服务器
    while (client->running) {
        struct sockaddr_in server_addr;
        client->sock = socket(AF_INET, SOCK_STREAM, 0);
        if (client->sock < 0) {
            perror("创建socket失败");
            sleep(3);
            continue;
        }

        memset(&server_addr, 0, sizeof(server_addr));
        server_addr.sin_family = AF_INET;
        server_addr.sin_port = htons(client->server_port);
        if (inet_pton(AF_INET, client->server_host, &server_addr.sin_addr) <= 0) {
            fprintf(stderr, "无效的服务器地址: %s\n", client->server_host);
            close(client->sock);
            client->sock = -1;
            sleep(3);
            continue;
        }

        printf("🔌 连接服务器 %s:%d ...\n", client->server_host, client->server_port);
        if (connect(client->sock, (struct sockaddr*)&server_addr, sizeof(server_addr)) < 0) {
            perror("连接失败");
            close(client->sock);
            client->sock = -1;
            sleep(3);
            continue;
        }

        printf("✅ 服务器连接成功\n");

        // 网络优化：关闭Nagle算法（改进2）
        int flag = 1;
        if (setsockopt(client->sock, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag)) < 0) {
            perror("⚠️ 设置TCP_NODELAY失败");
        } else {
            printf("✅ 已关闭Nagle算法\n");
        }

        // 网络优化：增大发送缓冲区（优化：从256KB增加到1MB，提升传输速度）
        int send_buf_size = 1024 * 1024;  // 1MB
        if (setsockopt(client->sock, SOL_SOCKET, SO_SNDBUF, &send_buf_size, sizeof(send_buf_size)) < 0) {
            perror("⚠️ 设置SO_SNDBUF失败");
        } else {
            printf("✅ 已设置发送缓冲区为1MB\n");
        }

        // 网络优化：增大接收缓冲区（优化：从256KB增加到1MB，提升传输速度）
        int recv_buf_size = 1024 * 1024;  // 1MB
        if (setsockopt(client->sock, SOL_SOCKET, SO_RCVBUF, &recv_buf_size, sizeof(recv_buf_size)) < 0) {
            perror("⚠️ 设置SO_RCVBUF失败");
        } else {
            printf("✅ 已设置接收缓冲区为1MB\n");
        }

        break;
    }

    // 合包发送优化：累积20-100ms的数据再发送（优化：减少延迟，快速响应，目标<1秒）
    // 计算目标字节数：16000 Hz * 2字节/样本 * 0.02秒 = 640字节（20ms）
    // 目标范围：640-3200字节（20-100ms）
    const size_t TARGET_BYTES_MIN = (size_t)(client->sample_rate * sizeof(int16_t) * 0.02);  // 20ms = 640字节（快速响应）
    const size_t TARGET_BYTES_MAX = (size_t)(client->sample_rate * sizeof(int16_t) * 0.1);  // 100ms = 3200字节

    // 发送缓冲区（用于累积音频数据）
    int16_t *send_buffer = (int16_t*)malloc(TARGET_BYTES_MAX);
    size_t send_buffer_size = 0;  // 当前缓冲区中的数据量（字节）

    // 发送循环
    float *audio_chunk = (float*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(float));
    int16_t *audio_int16 = (int16_t*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(int16_t));

    while (client->running) {
        if (client->sock < 0) {
            sleep(1);
            continue;
        }

        // 从队列获取音频（优化：缩短超时到10ms，更快获取数据用于合包，目标<1秒）
        size_t chunk_size = 0;
        if (circular_queue_get(client->audio_queue, audio_chunk, &chunk_size, 0.01) < 0) {
            // 超时，检查是否需要发送累积的数据
            if (send_buffer_size > 0) {
                // 确保是2的倍数（16-bit对齐）
                if (send_buffer_size % 2 != 0) {
                    fprintf(stderr, "⚠️ 超时发送时缓冲区大小不是2的倍数: %zu，丢弃最后1字节\n", send_buffer_size);
                    send_buffer_size--;
                }
                if (send_buffer_size > 0) {
                    uint32_t length = htonl((uint32_t)send_buffer_size);
                    if (send_exact(client->sock, &length, 4) < 0 ||
                        send_exact(client->sock, send_buffer, send_buffer_size) < 0) {
                        fprintf(stderr, "⚠️ 发送失败，连接断开\n");
                        close(client->sock);
                        client->sock = -1;
                        send_buffer_size = 0;
                        sleep(1);
                        continue;
                    }
                    printf("✅ 已发送合包数据: %zu 字节\n", send_buffer_size);
                    send_buffer_size = 0;
                }
            }
            continue;
        }

        // 编码音频
        encode_audio_float32_to_int16(audio_chunk, audio_int16, chunk_size);
        size_t payload_size = chunk_size * sizeof(int16_t);

        // 验证：确保编码后的数据是16bit对齐的（每个int16样本2字节）
        if (payload_size % 2 != 0) {
            fprintf(stderr, "⚠️ 编码后的数据长度不是2的倍数: %zu，跳过此块\n", payload_size);
            continue;
        }

        // 合包发送：累积到缓冲区
        if (send_buffer_size + payload_size <= TARGET_BYTES_MAX) {
            // 添加到缓冲区
            memcpy(send_buffer + (send_buffer_size / sizeof(int16_t)), audio_int16, payload_size);
            send_buffer_size += payload_size;

            // 当缓冲区达到目标大小时发送
            if (send_buffer_size >= TARGET_BYTES_MIN) {
                // 验证：确保发送的数据是16bit对齐的
                if (send_buffer_size % 2 != 0) {
                    // 如果不是2的倍数，丢弃最后一个字节
                    fprintf(stderr, "⚠️ 缓冲区大小不是2的倍数: %zu，丢弃最后1字节\n", send_buffer_size);
                    send_buffer_size--;
                }
                if (send_buffer_size > 0) {
                    uint32_t length = htonl((uint32_t)send_buffer_size);
                    if (send_exact(client->sock, &length, 4) < 0 ||
                        send_exact(client->sock, send_buffer, send_buffer_size) < 0) {
                        fprintf(stderr, "⚠️ 发送失败，连接断开\n");
                        close(client->sock);
                        client->sock = -1;
                        send_buffer_size = 0;
                        sleep(1);
                        continue;
                    }
                    printf("✅ 已发送合包数据: %zu 字节\n", send_buffer_size);
                    send_buffer_size = 0;
                }
            }
        } else {
            // 缓冲区已满，先发送现有数据
            if (send_buffer_size > 0) {
                // 确保是2的倍数
                if (send_buffer_size % 2 != 0) {
                    fprintf(stderr, "⚠️ 缓冲区大小不是2的倍数: %zu，丢弃最后1字节\n", send_buffer_size);
                    send_buffer_size--;
                }
                if (send_buffer_size > 0) {
                    uint32_t length = htonl((uint32_t)send_buffer_size);
                    if (send_exact(client->sock, &length, 4) < 0 ||
                        send_exact(client->sock, send_buffer, send_buffer_size) < 0) {
                        fprintf(stderr, "⚠️ 发送失败，连接断开\n");
                        close(client->sock);
                        client->sock = -1;
                        send_buffer_size = 0;
                        sleep(1);
                        continue;
                    }
                    printf("✅ 已发送合包数据: %zu 字节\n", send_buffer_size);
                    send_buffer_size = 0;
                }
            }

            // 如果新数据太大，直接发送
            if (payload_size > TARGET_BYTES_MAX) {
                uint32_t length = htonl((uint32_t)payload_size);
                if (send_exact(client->sock, &length, 4) < 0 ||
                    send_exact(client->sock, audio_int16, payload_size) < 0) {
                    fprintf(stderr, "⚠️ 发送失败，连接断开\n");
                    close(client->sock);
                    client->sock = -1;
                    sleep(1);
                    continue;
                }
                printf("✅ 已发送大块数据: %zu 字节\n", payload_size);
            } else {
                // 添加到缓冲区
                memcpy(send_buffer, audio_int16, payload_size);
                send_buffer_size = payload_size;
            }
        }
    }

    // 发送剩余的缓冲区数据（确保16-bit对齐）
    if (send_buffer_size > 0 && client->sock >= 0) {
        // 确保是2的倍数（16-bit对齐）
        if (send_buffer_size % 2 != 0) {
            fprintf(stderr, "⚠️ 最终发送时缓冲区大小不是2的倍数: %zu，丢弃最后1字节\n", send_buffer_size);
            send_buffer_size--;
        }
        if (send_buffer_size > 0) {
            uint32_t length = htonl((uint32_t)send_buffer_size);
            send_exact(client->sock, &length, 4);
            send_exact(client->sock, send_buffer, send_buffer_size);
            printf("✅ 已发送剩余数据: %zu 字节\n", send_buffer_size);
        }
    }

    free(send_buffer);

    free(audio_chunk);
    free(audio_int16);
    if (client->sock >= 0) {
        close(client->sock);
        client->sock = -1;
    }

    client->sender_thread_started = false;
    printf("🛑 发送线程退出\n");
    return NULL;
}

static void* receiver_thread_func(void *arg) {
    AudioClient *client = (AudioClient*)arg;
    printf("✅ 接收线程已启动\n");
    client->receiver_thread_started = true;

    uint8_t *header_buf = (uint8_t*)malloc(4);
    uint8_t *audio_buf = (uint8_t*)malloc(10 * 1024 * 1024);  // 最大10MB
    float *audio_float = (float*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(float));

    while (client->running) {
        if (client->sock < 0) {
            sleep(1);
            continue;
        }

        // 接收长度头
        if (recv_exact(client->sock, header_buf, 4) < 0) {
            fprintf(stderr, "⚠️ 接收长度头失败\n");
            close(client->sock);
            client->sock = -1;
            sleep(1);
            continue;
        }

        uint32_t length = ntohl(*(uint32_t*)header_buf);
        if (length == 0 || length > 10 * 1024 * 1024) {
            fprintf(stderr, "⚠️ 无效的数据长度: %u\n", length);
            continue;
        }

        // 验证：确保接收的数据长度是16-bit对齐的（2的倍数）
        if (length % 2 != 0) {
            fprintf(stderr, "⚠️ 接收的数据长度不是2的倍数: %u，丢弃最后1字节\n", length);
            length--;  // 丢弃最后一个字节
            if (length == 0) {
                continue;  // 如果丢弃后为空，跳过
            }
        }

        // 接收音频数据
        if (recv_exact(client->sock, audio_buf, length) < 0) {
            fprintf(stderr, "⚠️ 接收音频数据失败\n");
            close(client->sock);
            client->sock = -1;
            sleep(1);
            continue;
        }

        // 解码音频（int16 -> float32）
        size_t samples = length / sizeof(int16_t);
        if (samples > MAX_AUDIO_CHUNK_SIZE) {
            samples = MAX_AUDIO_CHUNK_SIZE;
        }

        decode_audio_int16_to_float32((int16_t*)audio_buf, audio_float, samples);

        // 放入播放队列（优化：减少日志输出，提升性能）
        circular_queue_put(client->playback_queue, audio_float, samples);

        // 關鍵修復：播放隊列有數據時「立即」停止錄音（在接收線程第一時間處理，不等待播放線程）
        // 原問題：只有播放線程會停錄音，但播放線程可能正忙於 snd_pcm_writei 或 50ms 超時等待，
        // 導致延遲數十到數百毫秒才停錄音，會錄進一兩個字
        if (client->app_ptr != NULL) {
            AudioClientApp *app = (AudioClientApp*)client->app_ptr;
            if (app->use_microphone) {
                pthread_mutex_lock(&app->capture_mutex);
                if (app->capture_enabled) {
                    app->capture_enabled = false;
                    pthread_cond_signal(&app->capture_cond);
                    pthread_mutex_unlock(&app->capture_mutex);
                    printf("⏸️ 錄音已立即停止（接收線程：播放隊列有數據）\n");
                } else {
                    pthread_mutex_unlock(&app->capture_mutex);
                }
            }
        }

        // 优化：减少日志输出频率，避免影响性能（每10个包打印一次）
        static int receive_count = 0;
        if (++receive_count % 10 == 0) {
            printf("✅ 已接收并放入播放队列: %zu 采样点 (共 %d 个包)\n", samples, receive_count);
        }
    }

    free(header_buf);
    free(audio_buf);
    free(audio_float);

    client->receiver_thread_started = false;
    printf("🛑 接收线程退出\n");
    return NULL;
}

static void* playback_thread_func(void *arg) {
    AudioClient *client = (AudioClient*)arg;
    AudioClientApp *app = (AudioClientApp*)client->app_ptr;  // 獲取 AudioClientApp 指針
    printf("✅ 播放线程已启动\n");
    client->playback_thread_started = true;

    // 使用 play.c 中的 ALSA 初始化代码
    snd_pcm_t *handle;
    snd_pcm_hw_params_t *params;
    snd_pcm_uframes_t period_size;
    int rc;
    const char *device = "default";

    // 打开PCM设备（参考 play.c）
    rc = snd_pcm_open(&handle, device, SND_PCM_STREAM_PLAYBACK, 0);
    if (rc < 0) {
        fprintf(stderr, "无法打开PCM设备 '%s': %s\n", device, snd_strerror(rc));
        fprintf(stderr, "提示: 树莓派上可以尝试 'plughw:0,0' 或 'hw:0,0'\n");
        client->playback_thread_started = false;
        return NULL;
    }

    // 设置硬件参数（参考 play.c）
    snd_pcm_hw_params_alloca(&params);
    rc = snd_pcm_hw_params_any(handle, params);
    if (rc < 0) {
        fprintf(stderr, "无法初始化硬件参数: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    rc = snd_pcm_hw_params_set_access(handle, params, SND_PCM_ACCESS_RW_INTERLEAVED);
    if (rc < 0) {
        fprintf(stderr, "无法设置访问类型: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    // 设置格式为 16-bit PCM（与服务器发送的格式一致）
    rc = snd_pcm_hw_params_set_format(handle, params, SND_PCM_FORMAT_S16_LE);
    if (rc < 0) {
        fprintf(stderr, "无法设置格式: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    // 设置采样率
    unsigned int sample_rate = client->sample_rate;
    rc = snd_pcm_hw_params_set_rate_near(handle, params, &sample_rate, 0);
    if (rc < 0) {
        fprintf(stderr, "无法设置采样率: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    if (sample_rate != (unsigned int)client->sample_rate) {
        printf("警告: 请求采样率 %d Hz，实际使用 %u Hz\n", client->sample_rate, sample_rate);
    }

    // 设置声道数
    rc = snd_pcm_hw_params_set_channels(handle, params, 1);
    if (rc < 0) {
        fprintf(stderr, "无法设置声道数: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    // 应用参数
    rc = snd_pcm_hw_params(handle, params);
    if (rc < 0) {
        fprintf(stderr, "无法设置硬件参数: %s\n", snd_strerror(rc));
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    // 获取周期大小（参考 play.c）
    snd_pcm_hw_params_get_period_size(params, &period_size, 0);
    printf("播放周期大小: %lu 帧\n", (unsigned long)period_size);

    // 优化：增大缓冲区大小，减少播放断续（设置缓冲区为4个周期）
    snd_pcm_uframes_t buffer_size_frames = period_size * 4;  // 4个周期，提供更多缓冲
    rc = snd_pcm_hw_params_set_buffer_size_near(handle, params, &buffer_size_frames);
    if (rc < 0) {
        fprintf(stderr, "⚠️ 设置缓冲区大小失败: %s，使用默认值\n", snd_strerror(rc));
    } else {
        printf("✅ 已设置缓冲区大小为 %lu 帧（%lu 个周期）\n",
               (unsigned long)buffer_size_frames, (unsigned long)(buffer_size_frames / period_size));
    }

    // 重新应用参数（缓冲区大小改变后需要重新应用）
    rc = snd_pcm_hw_params(handle, params);
    if (rc < 0) {
        fprintf(stderr, "⚠️ 重新应用硬件参数失败: %s\n", snd_strerror(rc));
    }

    // 分配缓冲区（参考 play.c）
    int bytes_per_frame = 1 * 16 / 8;  // 单声道，16-bit
    int buffer_size = period_size * bytes_per_frame;  // 仍然使用period_size作为写入块大小
    char *playback_buffer = (char *)malloc(buffer_size);
    if (!playback_buffer) {
        fprintf(stderr, "内存分配失败\n");
        snd_pcm_close(handle);
        client->playback_thread_started = false;
        return NULL;
    }

    // 优化：音频缓冲区，用于累积小块音频（参考Python版本的播放逻辑）
    // 目标：累积200ms或超时50ms就播放，让播放更平滑且响应更快（优化句间过渡）
    size_t buffer_target_samples = (size_t)(client->sample_rate * 0.2);  // 200ms（降低以加快响应）
    float *audio_buffer = (float*)malloc(MAX_AUDIO_CHUNK_SIZE * 10 * sizeof(float));  // 足够大的缓冲区
    size_t audio_buffer_size = 0;  // 当前缓冲区中的采样点数
    size_t audio_buffer_capacity = MAX_AUDIO_CHUNK_SIZE * 10;
    pthread_mutex_t buffer_mutex = PTHREAD_MUTEX_INITIALIZER;
    struct timespec last_buffer_time = {0, 0};
    bool has_last_buffer_time = false;

    // 从队列获取音频并播放
    float *audio_chunk = (float*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(float));
    int16_t *audio_int16 = (int16_t*)malloc(MAX_AUDIO_CHUNK_SIZE * sizeof(int16_t));

    printf("🔊 开始播放音频（使用音频缓冲，累积200ms或超时50ms播放，优化句间过渡）...\n");

    while (client->running) {
        // 修复：在循环开始时检查播放队列，如果有数据立即禁用录音
        if (app != NULL && app->use_microphone && circular_queue_size(client->playback_queue) > 0) {
            pthread_mutex_lock(&app->capture_mutex);
            if (app->capture_enabled) {
                app->capture_enabled = false;
                pthread_cond_signal(&app->capture_cond);
                pthread_mutex_unlock(&app->capture_mutex);
                // 等待录音线程停止
                struct timespec wait_ts;
                wait_ts.tv_sec = 0;
                wait_ts.tv_nsec = 100000000;  // 100ms
                nanosleep(&wait_ts, NULL);
            } else {
                pthread_mutex_unlock(&app->capture_mutex);
            }
        }

        bool should_play = false;
        size_t chunk_size = 0;

        // 从队列获取音频（优化：超时50ms，快速响应但给缓冲区时间累积）
        if (circular_queue_get(client->playback_queue, audio_chunk, &chunk_size, 0.05) < 0) {
            // 超时：检查缓冲区是否有足够数据需要播放
            if (!client->running) {
                // 线程退出中，播放所有剩余数据
                pthread_mutex_lock(&buffer_mutex);
                if (audio_buffer_size > 0) {
                    should_play = true;
                } else {
                    // 没有数据，退出循环
                    pthread_mutex_unlock(&buffer_mutex);
                    break;
                }
                pthread_mutex_unlock(&buffer_mutex);
            } else {
                // 正常超时检查（优化：更积极的播放策略，减少断续）
                pthread_mutex_lock(&buffer_mutex);
                if (audio_buffer_size > 0) {
                    // 如果缓冲区有数据且达到目标大小，播放它
                    if (audio_buffer_size >= buffer_target_samples) {
                        should_play = true;
                    } else if (has_last_buffer_time) {
                        // 检查是否超时100ms，或者缓冲区有至少100ms的数据
                        struct timespec current_time;
                        clock_gettime(CLOCK_REALTIME, &current_time);
                        double elapsed = (current_time.tv_sec - last_buffer_time.tv_sec) +
                                       (current_time.tv_nsec - last_buffer_time.tv_nsec) / 1e9;
                        size_t min_buffer_samples = (size_t)(client->sample_rate * 0.02);  // 至少20ms（降低以加快响应）
                        if (elapsed > 0.05 || audio_buffer_size >= min_buffer_samples) {  // 超时50ms或至少有20ms数据
                            should_play = true;
                            last_buffer_time = current_time;
                        }
                    } else {
                        // 没有时间戳，但缓冲区有数据，如果达到最小缓冲（20ms）就播放
                        size_t min_buffer_samples = (size_t)(client->sample_rate * 0.02);  // 至少20ms（降低以加快响应）
                        if (audio_buffer_size >= min_buffer_samples) {
                            should_play = true;
                            clock_gettime(CLOCK_REALTIME, &last_buffer_time);
                            has_last_buffer_time = true;
                        }
                    }
                }
                pthread_mutex_unlock(&buffer_mutex);

                if (!should_play) {
                    // 没有数据要播放，检查是否需要清除播放标志
                    pthread_mutex_lock(&buffer_mutex);
                    bool has_data = (audio_buffer_size > 0);
                    pthread_mutex_unlock(&buffer_mutex);

                    if (!has_data && circular_queue_size(client->playback_queue) == 0) {
                        // 没有数据，清除播放标志
                        pthread_mutex_lock(&client->playing_mutex);
                        client->is_playing = false;
                        pthread_mutex_unlock(&client->playing_mutex);
                    }
                    continue;  // 继续等待
                }
            }
        } else {
            // 收到音频数据，累积到缓冲区
            if (chunk_size == 0) {
                continue;
            }

            // 修复：一旦收到音频数据，立即禁用录音（完全避免回声）
            if (app != NULL && app->use_microphone) {
                pthread_mutex_lock(&app->capture_mutex);
                if (app->capture_enabled) {
                    app->capture_enabled = false;
                    pthread_cond_signal(&app->capture_cond);
                    pthread_mutex_unlock(&app->capture_mutex);
                    // 等待录音线程停止
                    struct timespec wait_ts;
                    wait_ts.tv_sec = 0;
                    wait_ts.tv_nsec = 100000000;  // 100ms
                    nanosleep(&wait_ts, NULL);
                    printf("⏸️ 录音已禁用（收到播放数据）\n");
                } else {
                    pthread_mutex_unlock(&app->capture_mutex);
                }
            }

            // 优化：批量处理音频数据范围检查（使用向量化操作，提升性能）
            // 确保音频数据在有效范围内
            for (size_t i = 0; i < chunk_size; i++) {
                if (audio_chunk[i] < -1.0f) audio_chunk[i] = -1.0f;
                else if (audio_chunk[i] > 1.0f) audio_chunk[i] = 1.0f;
            }

            // 累积到缓冲区
            pthread_mutex_lock(&buffer_mutex);
            if (audio_buffer_size + chunk_size <= audio_buffer_capacity) {
                memcpy(audio_buffer + audio_buffer_size, audio_chunk, chunk_size * sizeof(float));
                audio_buffer_size += chunk_size;

                // 更新最后缓冲区更新时间
                clock_gettime(CLOCK_REALTIME, &last_buffer_time);
                has_last_buffer_time = true;

                // 检查是否达到目标大小
                if (audio_buffer_size >= buffer_target_samples) {
                    should_play = true;
                }
            } else {
                // 缓冲区满，强制播放
                should_play = true;
            }
            pthread_mutex_unlock(&buffer_mutex);

            // 如果有数据要播放，設置播放標誌
            if (should_play) {
                // 設置播放標誌（录音已经在缓冲区达到150ms时被禁用了）
                pthread_mutex_lock(&client->playing_mutex);
                client->is_playing = true;
                pthread_mutex_unlock(&client->playing_mutex);
            }
        }

        // 播放缓冲区中的数据
        if (should_play) {
            // 修复：在播放前再次确保录音被禁用（双重保险）
            if (app != NULL && app->use_microphone) {
                pthread_mutex_lock(&app->capture_mutex);
                if (app->capture_enabled) {
                    app->capture_enabled = false;
                    pthread_cond_signal(&app->capture_cond);
                    printf("⏸️ 播放前再次确认录音已禁用\n");
                }
                pthread_mutex_unlock(&app->capture_mutex);
            }

            pthread_mutex_lock(&buffer_mutex);
            if (audio_buffer_size > 0) {
                // 将 float32 转换为 int16
                // 保留50ms数据作为过渡缓冲（让句间过渡更平滑）
                size_t keep_samples = (size_t)(client->sample_rate * 0.05);  // 保留50ms
                size_t samples_to_play = audio_buffer_size;

                // 如果数据量大于保留量，只播放部分数据，保留最后50ms
                if (samples_to_play > keep_samples) {
                    samples_to_play = audio_buffer_size - keep_samples;
                }
                // 如果数据量小于等于保留量，全部保留，不播放

                if (samples_to_play > MAX_AUDIO_CHUNK_SIZE) {
                    samples_to_play = MAX_AUDIO_CHUNK_SIZE;
                }

                // 如果 samples_to_play 为0，说明数据不足50ms，全部保留，不播放
                // 但是不清除 should_play，因为可能很快会有更多数据
                if (samples_to_play == 0) {
                    pthread_mutex_unlock(&buffer_mutex);
                    // 不播放，但不清除 should_play，等待更多数据
                    // 下次循环时，如果数据足够，会继续播放
                    break;  // 退出播放分支，继续主循环
                }

                encode_audio_float32_to_int16(audio_buffer, audio_int16, samples_to_play);

                // 分块播放
                size_t total_written = 0;
                size_t bytes_to_write = samples_to_play * sizeof(int16_t);

                while (total_written < bytes_to_write) {
                    size_t chunk_bytes = buffer_size;
                    if (chunk_bytes > bytes_to_write - total_written) {
                        chunk_bytes = bytes_to_write - total_written;
                    }

                    memcpy(playback_buffer, (char*)audio_int16 + total_written, chunk_bytes);
                    snd_pcm_uframes_t frames = chunk_bytes / bytes_per_frame;

                    rc = snd_pcm_writei(handle, playback_buffer, frames);

                    if (rc == -EPIPE) {
                        // 缓冲区下溢，重新准备设备（优化：减少日志输出，自动恢复）
                        snd_pcm_prepare(handle);
                        // 重试写入
                        rc = snd_pcm_writei(handle, playback_buffer, frames);
                        if (rc < 0) {
                            fprintf(stderr, "重试写入失败: %s\n", snd_strerror(rc));
                            break;
                        }
                    } else if (rc < 0) {
                        fprintf(stderr, "播放错误: %s\n", snd_strerror(rc));
                        break;
                    } else if (rc != (int)frames) {
                        // 短写是正常的，不需要打印警告（优化：减少日志输出）
                        // 继续写入剩余数据
                    }

                    total_written += chunk_bytes;
                }

                // 清空缓冲区（移除已播放的数据），保留的数据已经在播放时处理
                if (samples_to_play < audio_buffer_size) {
                    // 还有剩余数据（包括保留的50ms），移动剩余数据到开头
                    memmove(audio_buffer, audio_buffer + samples_to_play,
                           (audio_buffer_size - samples_to_play) * sizeof(float));
                    audio_buffer_size -= samples_to_play;
                } else {
                    // 所有数据都已播放（这种情况不应该发生，因为我们已经保留了数据）
                    audio_buffer_size = 0;
                }
            }
            pthread_mutex_unlock(&buffer_mutex);

            // 检查是否还有数据要播放
            pthread_mutex_lock(&buffer_mutex);
            bool has_more_data = (audio_buffer_size > 0);
            pthread_mutex_unlock(&buffer_mutex);

            if (!has_more_data && circular_queue_size(client->playback_queue) == 0) {
                // 缓冲区为空且队列为空，使用短等待（10ms）并持续检查队列
                // 在等待期间，如果新数据到来，立即退出等待继续播放
                struct timespec wait_ts;
                wait_ts.tv_sec = 0;
                wait_ts.tv_nsec = 10000000;  // 10ms（缩短以加快响应）

                bool has_new_data = false;
                // 检查5次，每次10ms，总共最多50ms
                for (int i = 0; i < 5; i++) {
                    nanosleep(&wait_ts, NULL);
                    if (circular_queue_size(client->playback_queue) > 0) {
                        has_new_data = true;
                        break;  // 有新数据，立即退出等待
                    }
                }

                // 如果等待期间没有新数据到来
                if (!has_new_data) {
                    // 确实没有更多数据要播放，清除播放标志
                    pthread_mutex_lock(&client->playing_mutex);
                    client->is_playing = false;
                    pthread_mutex_unlock(&client->playing_mutex);

                    // 修复：播放结束后等待更长时间再启用录音（300ms，确保所有回声消失）
                    struct timespec wait_after_playback;
                    wait_after_playback.tv_sec = 0;
                    wait_after_playback.tv_nsec = 300000000;  // 300ms（确保回声完全消失）
                    nanosleep(&wait_after_playback, NULL);

                    // 重新啟用錄音線程
                    if (app != NULL && app->use_microphone) {
                        audio_client_app_enable_capture(app, true);
                        printf("✅ 录音已重新启用（播放结束300ms后）\n");
                    }
                }
                // 如果等待期间有新数据到来，不启用录音，继续播放循环
            }
            // 如果还有数据，不等待，不启用录音，直接继续播放循环
        }
    }

    // 优化：在退出前，播放所有剩余数据
    printf("🔊 播放线程：开始播放剩余数据...\n");

    // 禁用錄音（如果正在播放剩余數據）
    if (app != NULL && app->use_microphone) {
        audio_client_app_enable_capture(app, false);
    }

    // 设置播放状态标志
    pthread_mutex_lock(&client->playing_mutex);
    client->is_playing = true;
    pthread_mutex_unlock(&client->playing_mutex);

    pthread_mutex_lock(&buffer_mutex);
    if (audio_buffer_size > 0) {
        size_t samples_to_play = audio_buffer_size;
        if (samples_to_play > MAX_AUDIO_CHUNK_SIZE) {
            samples_to_play = MAX_AUDIO_CHUNK_SIZE;
        }

        encode_audio_float32_to_int16(audio_buffer, audio_int16, samples_to_play);

        size_t total_written = 0;
        size_t bytes_to_write = samples_to_play * sizeof(int16_t);

        while (total_written < bytes_to_write) {
            size_t chunk_bytes = buffer_size;
            if (chunk_bytes > bytes_to_write - total_written) {
                chunk_bytes = bytes_to_write - total_written;
            }

            memcpy(playback_buffer, (char*)audio_int16 + total_written, chunk_bytes);
            snd_pcm_uframes_t frames = chunk_bytes / bytes_per_frame;

            rc = snd_pcm_writei(handle, playback_buffer, frames);

            if (rc == -EPIPE) {
                snd_pcm_prepare(handle);
            } else if (rc < 0) {
                break;
            }

            total_written += chunk_bytes;
        }

        // 修复：等待播放完全結束（增加到300ms，确保所有回声消失）
        struct timespec wait_ts;
        wait_ts.tv_sec = 0;
        wait_ts.tv_nsec = 300000000;  // 300ms（从50ms增加到300ms，确保回声完全消失）
        nanosleep(&wait_ts, NULL);

        printf("✅ 播放线程：已播放剩余数据，总计 %zu 采样点\n", samples_to_play);
    }
    pthread_mutex_unlock(&buffer_mutex);

    // 清除播放状态标志
    pthread_mutex_lock(&client->playing_mutex);
    client->is_playing = false;
    pthread_mutex_unlock(&client->playing_mutex);

    // 修复：播放结束后等待更长时间再启用录音（300ms，确保所有回声消失）
    struct timespec wait_after_playback;
    wait_after_playback.tv_sec = 0;
    wait_after_playback.tv_nsec = 300000000;  // 300ms
    nanosleep(&wait_after_playback, NULL);

    // 重新啟用錄音線程
    if (app != NULL && app->use_microphone) {
        audio_client_app_enable_capture(app, true);
        printf("✅ 录音已重新启用（播放结束300ms后）\n");
    }

    free(audio_buffer);

    // 等待所有数据播放完成（参考 play.c）
    snd_pcm_drain(handle);

    // 清理资源
    free(playback_buffer);
    free(audio_chunk);
    free(audio_int16);
    snd_pcm_close(handle);

    client->playback_thread_started = false;
    printf("🛑 播放线程退出\n");
    return NULL;
}

AudioClient* audio_client_create(CircularQueue *audio_queue, const char *server_host,
                                   int server_port, int sample_rate) {
    AudioClient *client = (AudioClient*)malloc(sizeof(AudioClient));
    if (!client) return NULL;

    memset(client, 0, sizeof(AudioClient));
    client->sock = -1;
    strncpy(client->server_host, server_host, sizeof(client->server_host) - 1);
    client->server_port = server_port;
    client->sample_rate = sample_rate;
    client->audio_queue = audio_queue;
    client->playback_queue = circular_queue_create(MAX_QUEUE_SIZE);
    client->is_playing = false;
    pthread_mutex_init(&client->playing_mutex, NULL);

    return client;
}

void audio_client_destroy(AudioClient *client) {
    if (!client) return;

    audio_client_stop(client);
    circular_queue_destroy(client->playback_queue);
    pthread_mutex_destroy(&client->playing_mutex);
    free(client);
}

int audio_client_start(AudioClient *client) {
    if (!client || client->running) return -1;

    client->running = true;

    pthread_create(&client->sender_thread, NULL, sender_thread_func, client);
    pthread_create(&client->receiver_thread, NULL, receiver_thread_func, client);
    pthread_create(&client->playback_thread, NULL, playback_thread_func, client);

    printf("🚀 AudioClient 已启动\n");
    return 0;
}

void audio_client_stop(AudioClient *client) {
    if (!client || !client->running) return;

    client->running = false;

    if (client->sock >= 0) {
        close(client->sock);
        client->sock = -1;
    }

    pthread_join(client->sender_thread, NULL);
    pthread_join(client->receiver_thread, NULL);
    pthread_join(client->playback_thread, NULL);

    printf("🛑 AudioClient 已停止\n");
}

bool audio_client_is_connected(AudioClient *client) {
    return client && client->sock >= 0 && client->running;
}

// =========================
// 音频客户端应用实现
// =========================

static void* alsa_capture_thread_func(void *arg) {
    AudioClientApp *app = (AudioClientApp*)arg;
    snd_pcm_t *handle = (snd_pcm_t*)app->alsa_handle;

    // 使用 audio.c 中的录音逻辑
    snd_pcm_uframes_t frames = app->alsa_period_size;
    char *buffer = app->alsa_buffer;

    float *chunk_buffer = (float*)malloc(app->sample_rate * app->chunk_duration * sizeof(float));
    size_t samples_needed = (size_t)(app->sample_rate * app->chunk_duration);
    size_t samples_collected = 0;

    printf("🎤 开始录音...\n");

    while (app->running) {
        // 使用條件變量等待錄音啟用（立即響應，無延遲）
        pthread_mutex_lock(&app->capture_mutex);
        while (!app->capture_enabled && app->running) {
            // 錄音被禁用，等待條件變量喚醒（立即阻塞，不輪詢）
            pthread_cond_wait(&app->capture_cond, &app->capture_mutex);
        }
        pthread_mutex_unlock(&app->capture_mutex);

        if (!app->running) {
            break;
        }

        // 在读取数据前，再次检查录音是否被禁用（双重检查，确保安全）
        pthread_mutex_lock(&app->capture_mutex);
        bool capture_enabled_before_read = app->capture_enabled;
        pthread_mutex_unlock(&app->capture_mutex);

        if (!capture_enabled_before_read) {
            // 录音被禁用，清空已累积的数据，然后继续等待
            samples_collected = 0;
            continue;
        }

        // 从 ALSA 读取音频（参考 audio.c）
        int rc = snd_pcm_readi(handle, buffer, frames);

        if (rc == -EPIPE) {
            // 缓冲区溢出（参考 audio.c）
            fprintf(stderr, "缓冲区溢出，重新准备设备\n");
            snd_pcm_prepare(handle);
        } else if (rc < 0) {
            fprintf(stderr, "读取错误: %s\n", snd_strerror(rc));
            break;
        } else if (rc != (int)frames) {
            fprintf(stderr, "短读，读取了 %d 帧（期望 %lu 帧）\n", rc, (unsigned long)frames);
        }

        if (rc > 0) {
            // 读取数据后，再次检查录音是否被禁用（防止在读取过程中被禁用）
            pthread_mutex_lock(&app->capture_mutex);
            bool capture_enabled_check = app->capture_enabled;
            pthread_mutex_unlock(&app->capture_mutex);

            // 如果录音被禁用，丢弃读取的数据和已累积的数据，不处理
            if (!capture_enabled_check) {
                samples_collected = 0;  // 清空已累积的数据
                continue;  // 丢弃数据，继续循环等待
            }

            // 转换为 float32 并累积（参考 audio.c 的数据处理）
            int16_t *audio_int16 = (int16_t*)buffer;
            size_t frames_read = (size_t)rc;

            pthread_mutex_lock(&app->buffer_mutex);
            for (size_t i = 0; i < frames_read; i++) {
                // 在处理每个样本前，再次检查（三重检查，确保安全）
                if (!app->capture_enabled) {
                    // 录音被禁用，清空已累积的数据，退出处理循环
                    samples_collected = 0;
                    break;
                }

                if (samples_collected < samples_needed) {
                    chunk_buffer[samples_collected++] = (float)audio_int16[i] / 32767.0f;
                }

                if (samples_collected >= samples_needed) {
                    // 放入队列前，最后一次检查
                    if (app->capture_enabled) {
                        // 放入队列
                        circular_queue_put(app->audio_queue, chunk_buffer, samples_collected);
                        printf("🎤 已放入音频队列: %zu 采样点 (时长: %.2f秒)\n",
                               samples_collected, (double)samples_collected / app->sample_rate);
                    }
                    samples_collected = 0;
                }
            }
            pthread_mutex_unlock(&app->buffer_mutex);
        }
    }

    free(chunk_buffer);
    printf("🛑 录音线程退出\n");
    return NULL;
}

// 控制錄音線程的啟用/禁用
void audio_client_app_enable_capture(AudioClientApp *app, bool enable) {
    if (!app) return;

    pthread_mutex_lock(&app->capture_mutex);
    app->capture_enabled = enable;
    pthread_mutex_unlock(&app->capture_mutex);

    // 立即喚醒等待的錄音線程（無延遲）
    pthread_cond_signal(&app->capture_cond);

    if (enable) {
        printf("✅ 錄音線程已啟用\n");
    } else {
        printf("⏸️ 錄音線程已暫停\n");
    }
}

static void* simulate_audio_thread_func(void *arg) {
    AudioClientApp *app = (AudioClientApp*)arg;
    size_t num_samples = (size_t)(app->sample_rate * app->chunk_duration);
    float *audio_data = (float*)malloc(num_samples * sizeof(float));
    int chunk_count = 0;

    while (app->running) {
        // 生成正弦波
        double freq = 440.0 + (chunk_count % 10) * 50.0;
        for (size_t i = 0; i < num_samples; i++) {
            double t = (double)i / app->sample_rate;
            audio_data[i] = (float)(0.5 * sin(2.0 * M_PI * freq * t));
        }

        circular_queue_put(app->audio_queue, audio_data, num_samples);
        printf("📊 生成音频块 #%d (频率: %.0fHz)\n", ++chunk_count, freq);

        // 使用 nanosleep 替代 usleep（更标准）
        struct timespec sleep_time;
        sleep_time.tv_sec = (time_t)app->chunk_duration;
        sleep_time.tv_nsec = (long)((app->chunk_duration - sleep_time.tv_sec) * 1e9);
        nanosleep(&sleep_time, NULL);
    }

    free(audio_data);
    return NULL;
}

AudioClientApp* audio_client_app_create(const char *server_host, int server_port,
                                        int sample_rate, double chunk_duration,
                                        bool use_microphone) {
    AudioClientApp *app = (AudioClientApp*)malloc(sizeof(AudioClientApp));
    if (!app) return NULL;

    memset(app, 0, sizeof(AudioClientApp));
    app->sample_rate = sample_rate;
    app->chunk_duration = chunk_duration;
    app->use_microphone = use_microphone;
    strncpy(app->alsa_device, "default", sizeof(app->alsa_device) - 1);
    pthread_mutex_init(&app->buffer_mutex, NULL);

    // 初始化錄音控制標誌
    app->capture_enabled = true;  // 默認啟用錄音
    pthread_mutex_init(&app->capture_mutex, NULL);
    pthread_cond_init(&app->capture_cond, NULL);  // 初始化條件變量

    // 优化：chunk_duration从2.0秒减少到0.5秒，快速响应（参考Python版本）
    if (chunk_duration > 0.5) {
        app->chunk_duration = 0.5;  // 限制最大为0.5秒
    }

    // 创建音频队列
    app->audio_queue = circular_queue_create(MAX_QUEUE_SIZE);

    // 创建音频客户端
    app->client = audio_client_create(app->audio_queue, server_host, server_port, sample_rate);

    // 設置 AudioClient 的 app_ptr
    app->client->app_ptr = app;

    return app;
}

void audio_client_app_destroy(AudioClientApp *app) {
    if (!app) return;

    audio_client_app_stop(app);

    if (app->alsa_handle) {
        snd_pcm_close((snd_pcm_t*)app->alsa_handle);
    }
    if (app->alsa_buffer) {
        free(app->alsa_buffer);
    }
    if (app->audio_buffer) {
        free(app->audio_buffer);
    }

    audio_client_destroy(app->client);
    circular_queue_destroy(app->audio_queue);
    pthread_mutex_destroy(&app->buffer_mutex);
    pthread_mutex_destroy(&app->capture_mutex);  // 清理 capture_mutex
    pthread_cond_destroy(&app->capture_cond);     // 清理條件變量
    free(app);
}

int audio_client_app_start(AudioClientApp *app) {
    if (!app || app->running) return -1;

    printf("============================================================\n");
    printf("🎤 音频客户端启动\n");
    printf("============================================================\n");
    printf("服务器地址: %s:%d\n",
           app->client->server_host, app->client->server_port);
    printf("采样率: %d Hz\n", app->sample_rate);
    printf("音频块时长: %.1f 秒\n", app->chunk_duration);
    printf("模式: %s\n", app->use_microphone ? "麦克风输入" : "模拟音频数据");
    printf("============================================================\n");

    app->running = true;

    // 启动音频客户端
    audio_client_start(app->client);
    sleep(1);  // 等待连接建立

    if (app->use_microphone) {
        // 使用 audio.c 中的 ALSA 初始化代码
        snd_pcm_t *handle;
        snd_pcm_hw_params_t *params;
        snd_pcm_uframes_t frames;
        int rc;
        unsigned int sample_rate = app->sample_rate;

        printf("设备: %s\n", app->alsa_device);
        printf("采样率: %d Hz\n", app->sample_rate);
        printf("声道: 1\n");
        printf("位深度: 16 bit\n");

        // 打开PCM设备（参考 audio.c）
        rc = snd_pcm_open(&handle, app->alsa_device, SND_PCM_STREAM_CAPTURE, 0);
        if (rc < 0) {
            fprintf(stderr, "无法打开PCM设备 '%s': %s\n", app->alsa_device, snd_strerror(rc));
            fprintf(stderr, "提示: 树莓派上可以尝试 'plughw:0,0' 或 'hw:0,0'\n");
            return -1;
        }

        app->alsa_handle = handle;

        // 设置硬件参数（参考 audio.c）
        snd_pcm_hw_params_alloca(&params);
        rc = snd_pcm_hw_params_any(handle, params);
        if (rc < 0) {
            fprintf(stderr, "无法初始化硬件参数: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        rc = snd_pcm_hw_params_set_access(handle, params, SND_PCM_ACCESS_RW_INTERLEAVED);
        if (rc < 0) {
            fprintf(stderr, "无法设置访问类型: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        rc = snd_pcm_hw_params_set_format(handle, params, SND_PCM_FORMAT_S16_LE);
        if (rc < 0) {
            fprintf(stderr, "无法设置格式: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        rc = snd_pcm_hw_params_set_rate_near(handle, params, &sample_rate, 0);
        if (rc < 0) {
            fprintf(stderr, "无法设置采样率: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        // 获取实际设置的采样率（参考 audio.c）
        unsigned int actual_rate;
        snd_pcm_hw_params_get_rate(params, &actual_rate, 0);
        if (actual_rate != sample_rate) {
            printf("警告: 请求采样率 %d Hz，实际使用 %d Hz\n", sample_rate, actual_rate);
            sample_rate = actual_rate;
        }

        rc = snd_pcm_hw_params_set_channels(handle, params, 1);
        if (rc < 0) {
            fprintf(stderr, "无法设置声道数: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        // 应用参数（参考 audio.c）
        rc = snd_pcm_hw_params(handle, params);
        if (rc < 0) {
            fprintf(stderr, "无法设置硬件参数: %s\n", snd_strerror(rc));
            snd_pcm_close(handle);
            return -1;
        }

        // 获取每次读取的帧数（参考 audio.c）
        snd_pcm_hw_params_get_period_size(params, &frames, 0);
        app->alsa_period_size = frames;
        printf("每次读取帧数: %lu\n", (unsigned long)frames);

        // 分配缓冲区（参考 audio.c）
        int buffer_size = frames * 1 * 16 / 8;  // 单声道，16-bit
        app->alsa_buffer = (char *)malloc(buffer_size);
        if (!app->alsa_buffer) {
            fprintf(stderr, "内存分配失败\n");
            snd_pcm_close(handle);
            return -1;
        }

        pthread_create(&app->capture_thread, NULL, alsa_capture_thread_func, app);
        printf("✅ 麦克风已启动\n");
    } else {
        pthread_create(&app->simulate_thread, NULL, simulate_audio_thread_func, app);
        printf("✅ 模拟音频生成已启动\n");
    }

    return 0;
}

void audio_client_app_stop(AudioClientApp *app) {
    if (!app || !app->running) return;

    printf("\n正在停止客户端...\n");
    app->running = false;

    // 喚醒等待條件變量的錄音線程，讓它能夠退出
    pthread_cond_signal(&app->capture_cond);

    if (app->use_microphone && app->capture_thread) {
        pthread_join(app->capture_thread, NULL);
    }
    if (!app->use_microphone && app->simulate_thread) {
        pthread_join(app->simulate_thread, NULL);
    }

    audio_client_stop(app->client);
    printf("✅ 客户端已停止\n");
}

void audio_client_app_wait(AudioClientApp *app) {
    if (!app) return;

    printf("\n按 Ctrl+C 停止客户端...\n\n");
    while (app->running) {
        sleep(1);
    }
}

// =========================
// Linux ALSA client: audio_client [use_microphone] [server_ipv4] [port]
int main(int argc, char *argv[]) {
    bool use_microphone = argc < 2 || atoi(argv[1]) != 0;
    const char *server_host = argc > 2 ? argv[2] : "127.0.0.1";
    int server_port = argc > 3 ? atoi(argv[3]) : 9000;
    if (server_port < 1 || server_port > 65535) return 2;
    AudioClientApp *app = audio_client_app_create(
        server_host, server_port,
        SAMPLE_RATE, CHUNK_DURATION_DEFAULT,
        use_microphone
    );

    if (!app) {
        fprintf(stderr, "创建客户端失败\n");
        return 1;
    }

    if (audio_client_app_start(app) < 0) {
        fprintf(stderr, "启动客户端失败\n");
        audio_client_app_destroy(app);
        return 1;
    }

    // 设置信号处理
    signal(SIGINT, SIG_DFL);
    signal(SIGTERM, SIG_DFL);

    audio_client_app_wait(app);
    audio_client_app_stop(app);
    audio_client_app_destroy(app);

    return 0;
}
