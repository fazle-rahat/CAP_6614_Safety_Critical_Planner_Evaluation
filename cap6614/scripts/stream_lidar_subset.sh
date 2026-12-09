#!/bin/bash
# Stream the 32 navtest LiDAR shards and keep only the MergedPointCloud files listed in patterns.txt
# (current frame of every navtest scene; build it with lidar_patterns.py)
# -> $OPENSCENE_DATA_ROOT/sensor_blobs/test/<log>/MergedPointCloud/. Run after "source env.sh".
# Nothing but the wanted .pcd files touches disk. Resumable per shard.
C=$CAP_ROOT
DST=$OPENSCENE_DATA_ROOT/sensor_blobs/test
mkdir -p "$DST" "$C/data/lidar_dl"
[ -s $C/data/lidar_dl/patterns.txt ] || python "$C/scripts/lidar_patterns.py"
B=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_sensor_test_lidar
one() {
  s=$1; [ -e $C/data/lidar_dl/done_lidar_$s ] && return
  for try in 1 2 3; do
    curl -sfL --retry 5 $B/openscene_sensor_test_lidar_$s.tgz | tar -xz -C $DST --strip-components=3 -T $C/data/lidar_dl/patterns.txt 2>$C/data/lidar_dl/err_$s.txt
    st=("${PIPESTATUS[@]}")
    # tar exits 2 with "Not found in archive" for patterns in other shards -- expected; curl must be 0
    if [ "${st[0]}" = 0 ]; then touch $C/data/lidar_dl/done_lidar_$s; echo "shard $s done $(date +%T)"; return; fi
    echo "shard $s curl failed (${st[*]}) try $try"
  done
}
export -f one; export B C DST
seq 0 31 | xargs -P 6 -I{} bash -c 'one {}'
echo "LIDAR_ALL_DONE $(find $DST -path '*MergedPointCloud/*.pcd' | wc -l) pcd files"
