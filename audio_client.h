#ifndef AUDIO_CLIENT_H
#define AUDIO_CLIENT_H

#define AUDIO_CLIENT_H_VERSION 2  /* 必须包含 discard_send_buffer/discard_mutex */

#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <pthread.h>

// 常量定义
#define SAMPLE_RATE 16000
#define CHANNELS 1
#define SAMPLE_SIZE 16  // 16-bit
#define MAX_QUEUE_SIZE 50  // 优化：从20增加到50，提供更多缓冲（参考Python版本）
#define MAX_AUDIO_CHUNK_SIZE (SAMPLE_RATE * 10)  // 最多10秒音频
#define SERVER_HOST_DEFAULT "127.0.0.1"
#define SERVER_PORT_DEFAULT 9000
#define CHUNK_DURATION_DEFAULT 0.5  // 优化：从2.0秒减少到0.5秒，快速响应（参考Python版本）

// 队列项结构（前向声明，实际定义在.c文件中）
typedef struct QueueItem QueueItem;

// 前向声明 AudioClientApp（确保类型正确识别）
typedef struct AudioClientApp AudioClientApp;

// 循环队列结构
typedef struct {
    QueueItem *items;  // 存储队列项
    size_t size;
    size_t capacity;
    size_t head;
    size_t tail;
    pthread_mutex_t mutex;
    pthread_cond_t not_empty;
    pthread_cond_t not_full;
} CircularQueue;

// 音频客户端结构
struct AudioClient {
    int sock;
    char server_host[256];
    int server_port;
    bool running;

    pthread_t sender_thread;
    pthread_t receiver_thread;
    pthread_t playback_thread;
    pthread_t monitor_thread;

    bool sender_thread_started;
    bool receiver_thread_started;
    bool playback_thread_started;

    CircularQueue *audio_queue;
    CircularQueue *playback_queue;

    int sample_rate;

    bool is_playing;
    pthread_mutex_t playing_mutex;

    void *app_ptr;

    bool discard_send_buffer;
    pthread_mutex_t discard_mutex;
};
typedef struct AudioClient AudioClient;

// 音频客户端应用结构
struct AudioClientApp {
    AudioClient *client;
    CircularQueue *audio_queue;

    // ALSA 录音相关
    void *alsa_handle;  // snd_pcm_t*
    char alsa_device[64];
    unsigned int alsa_period_size;
    char *alsa_buffer;
    pthread_t capture_thread;
    bool use_microphone;

    // 錄音控制（用於在播放時關閉錄音線程）
    atomic_bool capture_enabled;  // 控制錄音線程是否運行（atomic 確保 PC 上跨線程可見）
    pthread_mutex_t capture_mutex;  // 配合 cond_wait
    pthread_cond_t capture_cond;    // 條件變量，用於立即喚醒/阻塞錄音線程

    // 音频缓冲区（用于累积音频块）
    float *audio_buffer;
    size_t audio_buffer_size;
    size_t audio_buffer_capacity;
    pthread_mutex_t buffer_mutex;

    // 模拟音频相关
    pthread_t simulate_thread;

    // 参数
    int sample_rate;
    double chunk_duration;
    bool running;
};

// 循环队列函数
CircularQueue* circular_queue_create(size_t maxsize);
void circular_queue_destroy(CircularQueue *queue);
int circular_queue_put(CircularQueue *queue, const float *data, size_t size);
int circular_queue_get(CircularQueue *queue, float *data, size_t *size, double timeout);
size_t circular_queue_size(CircularQueue *queue);
void circular_queue_clear(CircularQueue *queue);  // 清空隊列，丟棄待發送的音訊

// 音频客户端函数
AudioClient* audio_client_create(CircularQueue *audio_queue, const char *server_host, int server_port, int sample_rate);
void audio_client_destroy(AudioClient *client);
int audio_client_start(AudioClient *client);
void audio_client_stop(AudioClient *client);
bool audio_client_is_connected(AudioClient *client);

// 音频客户端应用函数
AudioClientApp* audio_client_app_create(const char *server_host, int server_port,
                                        int sample_rate, double chunk_duration,
                                        bool use_microphone);
void audio_client_app_destroy(AudioClientApp *app);
int audio_client_app_start(AudioClientApp *app);
void audio_client_app_stop(AudioClientApp *app);
void audio_client_app_wait(AudioClientApp *app);
void audio_client_app_enable_capture(AudioClientApp *app, bool enable);

// 工具函数
int recv_exact(int sock, void *buf, size_t n);
int send_exact(int sock, const void *buf, size_t n);
void encode_audio_float32_to_int16(const float *input, int16_t *output, size_t samples);
void decode_audio_int16_to_float32(const int16_t *input, float *output, size_t samples);

#endif // AUDIO_CLIENT_H
