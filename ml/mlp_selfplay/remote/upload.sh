#!/bin/bash
# upload.sh LOCAL REMOTE_PATH: gzip+base64 in small chunks so no TCP segment hits the black-holed MTU.
src=$1; dst=$2; pane=1:0.0; tmp="$dst.b64"
b64=$(gzip -9c "$src" | base64 -w0)
tmux send-keys -t $pane "Remove-Item '$tmp' -ea 0" Enter; sleep 1
for ((i=0; i<${#b64}; i+=400)); do
  tmux send-keys -t $pane -l "Add-Content '$tmp' '${b64:i:400}' -NoNewline"; tmux send-keys -t $pane Enter; sleep 0.7
done
tmux send-keys -t $pane -l "\$zb=[Convert]::FromBase64String((Get-Content '$tmp' -Raw)); \$zs=New-Object IO.Compression.GZipStream((New-Object IO.MemoryStream(,\$zb)),[IO.Compression.CompressionMode]::Decompress); \$zr=New-Object IO.StreamReader(\$zs); [IO.File]::WriteAllText('$dst', \$zr.ReadToEnd()); \$zr.Close(); Remove-Item '$tmp'; 'MD5 ' + (Get-FileHash '$dst' -Algorithm MD5).Hash.ToLower()"
tmux send-keys -t $pane Enter
echo "local MD5 $(md5sum < "$src" | cut -c1-32)"
