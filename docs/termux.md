# Menjalankan server di telefon (Termux)

**Status jujur:** diuji pada SATU telefon (POCO F5 Pro, HyperOS): pemasangan dalam `proot-distro` Ubuntu, `pytest`, ujian kering, mesej
Telegram, import data melalui bot Telegram, dan server berjalan di latar dalam `tmux` (kitaran 15 minit tanpa ralat selama lebih kurang
satu jam). **Belum diuji:** daya tahan semalaman dengan skrin mati, selepas telefon dimulakan semula (Termux:Boot), dan sama ada
HyperOS akhirnya mematikan Termux. Pelajaran daripada ujian itu: LightGBM memerlukan `libgomp1`; fail bukan media tidak dapat dibaca
Termux dari folder Muat Turun pada telefon itu (gunakan `data-import --from-telegram`). Jika satu langkah gagal, salin **teks ralat penuh**.
Salin dan tampal arahan; jangan menaip dengan tangan (satu huruf salah, contohnya `script` bukan `scripts`, menyebabkan "No such file").

## Peraturan utama: SATU hos sahaja
Laptop dan telefon **tidak boleh** menjalankan bot serentak pada data yang berasingan: mesej Telegram akan berganda dan buku rekod (ledger)
berpecah. Sebelum telefon mula, **matikan tugas laptop** (PowerShell):

    Get-ScheduledTask -TaskName "Signalbot*" | Disable-ScheduledTask

Untuk kembali ke laptop: hentikan server telefon, `data-export` dari telefon, `data-import --overwrite` di laptop, kemudian
`Get-ScheduledTask -TaskName "Signalbot*" | Enable-ScheduledTask`.
Server juga menyimpan fail kunci `server.lock` supaya dua server tidak berjalan pada folder data yang sama (tetapi kunci tidak dapat
melindungi dua folder data pada dua mesin; itu tanggungjawab anda).

## 0. Tetapan telefon (Xiaomi/HyperOS)
Dari dontkillmyapp.com/xiaomi (nama menu boleh beza mengikut versi HyperOS): kunci aplikasi Termux dalam senarai "recent apps"; hidupkan
**Autostart** untuk Termux; Tetapan bateri Termux = **No restrictions**; benarkan **keep running after screen off**. Biarkan telefon dicas dan
di Wi-Fi.

## 1. Pasang Termux
Pasang **Termux dari F-Droid** (versi Google Play tidak lagi dikemas kini mengikut pasukan Termux). Pasang juga **Termux:Boot** jika mahu bot
bermula sendiri selepas telefon dihidupkan semula.

## 2. Persediaan (dalam Termux, satu arahan sekali)
Disyorkan: Ubuntu dalam `proot-distro` (glibc, supaya roda aarch64 PyPI untuk lightgbm/pandas boleh dipasang). Ini andaian terbaik, belum terbukti.

    pkg update
    pkg install -y proot-distro git
    proot-distro install ubuntu
    proot-distro login ubuntu

Dalam Ubuntu:

    apt update
    apt install -y python3 python3-pip python3-venv git libgomp1
    git clone https://github.com/amartaross104-oss/project-claude
    cd project-claude
    python3 -m venv .venv
    . .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest -q

Jika `pytest` lulus, pemasangan berjaya. `libgomp1` diperlukan oleh LightGBM (tanpanya larian sebenar gagal dengan
`libgomp.so.1: cannot open shared object file`; ditemui pada telefon sebenar). Ujian `test_lightgbm_runtime.py` melatih model LightGBM sebenar.

## 3. Token Telegram (jangan tampal dalam sembang atau repo)
Taip sendiri pada telefon; nilai tidak dipaparkan:

    read -rsp "Tampal token: " T
    printf 'export TELEGRAM_BOT_TOKEN=%s\n' "$T" > ~/.signalbot.env
    unset T
    read -rp "Chat ID: " C
    printf 'export TELEGRAM_CHAT_ID=%s\n' "$C" >> ~/.signalbot.env
    unset C
    chmod 600 ~/.signalbot.env

(Jalankan satu baris sekali.) Jika token pernah terdedah, `/revoke` dalam BotFather dahulu dan guna token baharu.

## 4. Ujian kering (tiada apa dihantar atau direkod)

    bash scripts/termux/run_server.sh --dry-run --steps 1

## 5. Pindahkan data (hanya semasa beralih hos)
Di laptop (selepas tugas dimatikan): `python -m signalbot data-export` (zip `signalbot-data-<tarikh>.zip` dalam folder data).

**Cara disyorkan: melalui bot Telegram** (tidak melibatkan storan Android). Hantar zip itu ke chat **bot** anda (bukan Saved Messages; dari
Saved Messages gunakan Forward ke chat bot). Dalam 24 jam, dari Termux (bukan Ubuntu):

    proot-distro login ubuntu -- bash project-claude/scripts/termux/run_cli.sh data-import --from-telegram

Hanya fail daripada chat anda sendiri (TELEGRAM_CHAT_ID) diterima; orang lain yang menghantar fail ke bot diabaikan. Selepas berjaya, padam
mesej zip itu daripada chat. Import tidak menimpa fail sedia ada kecuali `--overwrite`; data pasaran dimuat turun semula secara automatik.

Cara lain (TIDAK berjaya pada telefon pertama yang dicuba): salin zip ke `~/storage/downloads` (`termux-setup-storage`) atau kongsi fail
ke Termux. Android 11+ mungkin menyembunyikan fail bukan media daripada Termux; punca sebenar tidak disahkan.

## 6. Jalankan (diuji)
Dari Termux (bukan Ubuntu; baris `$`). `pkg install -y tmux` sekali sahaja. Kemudian:

    tmux new -s bot

Dalam `tmux`, sama seperti tugas scalping Windows:

    termux-wake-lock; proot-distro login ubuntu -- bash project-claude/scripts/termux/run_server.sh --gold-interval 15m --max-per-day 10 --stack 3

Server mengumumkan dirinya ke Telegram, kemudian menyemak setiap 15 minit (baris `[skip] ... model not confident` ialah normal). Tinggalkan
di latar: tekan CTRL, `b`, kemudian `d` (muncul `[detached (from session bot)]`). Lihat semula: `tmux attach -t bot` (jika skrin kosong dengan
`[3/28]` di penjuru, tekan `q` untuk keluar dari mod skrol). Hentikan: attach, kemudian Ctrl+C.
Semak log tanpa attach:

    proot-distro login ubuntu -- tail -n 20 project-claude/data/server.log

Selepas telefon dimulakan semula server TIDAK bermula sendiri (Termux:Boot belum disediakan atau diuji): ulang `tmux new -s bot` dan arahan di atas.
Jika Termux dimatikan secara paksa dan server enggan bermula kerana kunci lama, tunggu 3 minit atau tambah `--force` pada arahan.

## Alternatif: VPS
Pelayan Linux kecil berjalan 24 jam tanpa tetapan bateri. Langkah `git clone`, `pip install`, token dan `run_server.sh` sama (tanpa proot/Termux).
