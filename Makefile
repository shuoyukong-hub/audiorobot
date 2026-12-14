CC = gcc
CFLAGS = -Wall -Wextra -O2 -std=c11 -pthread -I. -D_POSIX_C_SOURCE=200809L
LDFLAGS = -lpthread -lasound -lm

# 目标文件
TARGET = audio_client
SOURCES = audio_client.c
HEADERS = audio_client.h

# 默认目标
all: $(TARGET)

# 编译主程序
$(TARGET): $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SOURCES) $(LDFLAGS)

# 清理
clean:
	rm -f $(TARGET) *.o

# 安装（可选）
install: $(TARGET)
	cp $(TARGET) /usr/local/bin/

# 卸载（可选）
uninstall:
	rm -f /usr/local/bin/$(TARGET)

.PHONY: all clean install uninstall
