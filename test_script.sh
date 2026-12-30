#!/bin/bash

FILE_YAML="$1"
# 只取文件名（去掉路径），再取主名（去掉后缀）
BASENAME=$(basename "$FILE_YAML")          # analyze_parallel.yaml
NAME="${BASENAME%.*}"                     # analyze_parallel

llmsim analyze -c "${FILE_YAML}" -o "out/${NAME}/analyze"
llmsim profile -c "${FILE_YAML}" -o "out/${NAME}/profile"