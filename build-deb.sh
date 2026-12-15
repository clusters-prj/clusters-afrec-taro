#!/bin/sh
# 使い方: ./build-deb.sh 0.1.0   → dist/clusters-afrec-taro_0.1.0_all.deb
set -eu
ver=${1:?バージョンを指定してください}
cd "$(dirname "$0")"
name=clusters-afrec-taro
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
chmod 755 "$root"
umask 022

install -Dm644 core.py "$root/usr/share/$name/core.py"
install -Dm644 afureco.py "$root/usr/share/$name/afureco.py"
install -Dm644 README.md "$root/usr/share/doc/$name/README.md"
mkdir -p "$root/usr/bin" "$root/usr/share/applications" "$root/DEBIAN"

cat > "$root/usr/bin/$name" <<EOT
#!/bin/sh
exec /usr/bin/python3 /usr/share/$name/afureco.py "\$@"
EOT
chmod 755 "$root/usr/bin/$name"

cat > "$root/usr/share/applications/$name.desktop" <<EOT
[Desktop Entry]
Type=Application
Name=アフレコ太郎
Comment=アフレコ収録ソフト
Exec=$name %f
Icon=audio-input-microphone
Terminal=false
Categories=AudioVideo;Audio;Recorder;
EOT

cat > "$root/DEBIAN/control" <<EOT
Package: $name
Version: $ver
Architecture: all
Maintainer: clusters-prj <apt@clusters-prj.com>
Depends: python3, python3-pyside6.qtcore, python3-pyside6.qtgui, python3-pyside6.qtwidgets, python3-opencv, python3-numpy, python3-sounddevice, python3-soundfile, libportaudio2, ffmpeg
Section: sound
Priority: optional
Description: アフレコ収録ソフト
 映像を見ながら声を録音し、テイクを選んで書き出す。
EOT

mkdir -p dist
dpkg-deb --root-owner-group --build "$root" "dist/${name}_${ver}_all.deb"
