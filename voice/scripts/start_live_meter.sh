#!/bin/bash
# Pi 5 live meter-voice deployment for the current calibrated installation.
# Installation artifacts NOT redistributed here: /home/admin/meter_face_ref.png
# (reference view of the physical meter) and the piper/sherpa runtime weights.
set -u

pkill -f '[p]ipeline_vad' 2>/dev/null
sleep 1

card_for_usbid() {
    local want="$1" f id n
    for f in /proc/asound/card*/usbid; do
        [ -r "$f" ] || continue
        id=$(cat "$f" 2>/dev/null)
        if [ "$id" = "$want" ]; then
            n=$(echo "$f" | sed -n 's#.*/card\([0-9][0-9]*\)/usbid#\1#p')
            if [ -n "$n" ]; then
                echo "$n"
                return 0
            fi
        fi
    done
    return 1
}

# Resolve devices by stable USB VID:PID; ALSA card names/indexes drift across reboots.
MIC_CARD=$(card_for_usbid 08bb:2902 || true)
SPK_CARD=$(card_for_usbid 1b3f:2008 || true)

if [ -z "$MIC_CARD" ]; then
    echo "ERROR: USB microphone 08bb:2902 not enumerated" >&2
    exit 1
fi

amixer -c "$MIC_CARD" cset numid=3 12 >/dev/null 2>&1
amixer -c "$MIC_CARD" cset numid=4 off >/dev/null 2>&1

cd ~/rule-intelligence-vision-box || exit 1
export PIPE_MIC="plughw:${MIC_CARD},0"

if [ -n "$SPK_CARD" ]; then
    amixer -c "$SPK_CARD" cset numid=6 20,20 >/dev/null 2>&1
    amixer -c "$SPK_CARD" cset numid=5 on >/dev/null 2>&1
    export PIPE_TTS_DEVICE="plughw:${SPK_CARD},0"
    export PIPE_TTS=1
    echo "audio: mic card=$MIC_CARD speaker card=$SPK_CARD"
else
    echo "WARN: USB speaker 1b3f:2008 not enumerated; TTS disabled" >&2
    export PIPE_TTS=0
fi

export PIPE_CAMERA=1
export PIPE_CAMERA_DEV='/dev/v4l/by-id/usb-HD_720P_Webcam_HD_720P_Webcam_20130901-video-index0'
export PIPE_CAMERA_INTERVAL=90
export PIPE_CAMERA_WIDTH=1280
export PIPE_CAMERA_HEIGHT=720
export PIPE_CAMERA_CONTROLS='sharpness=5,contrast=32'

export PIPE_METER=1
export PIPE_METER_STRIP='385,380,555,430'
export PIPE_METER_QUAD='385,428,385,395,488,407,488,440'
export PIPE_METER_LOCATOR='orb'
export PIPE_METER_REFERENCE='/home/admin/meter_face_ref.png'
export PIPE_METER_REFERENCE_QUAD='145,218,145,185,248,197,248,230'
export PIPE_METER_OCR='wheelnet'
export PIPE_METER_WHEEL_MODEL='/home/admin/rule-intelligence-vision-box/models/wheel_net_meter.pt'
export PIPE_METER_DECIMAL_PLACES=1
export PIPE_METER_ROTATIONS='0'
export PIPE_METER_EXPECTED_DIGITS=5
export PIPE_METER_CONSENSUS=1
export PIPE_METER_MULTIFRAME=1
export PIPE_METER_TIMEOUT=60
unset PIPE_SCENE_COUNTS

nohup venv/bin/python voice/pipeline_vad.py >/tmp/pipe_stdout.log 2>&1 &
echo started pid=$!
