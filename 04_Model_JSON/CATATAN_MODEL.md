# Catatan pembuatan model

- Dataset asli: 205 baris.
- Interval aktual: median 20 detik; mayoritas sekitar 17–23 detik.
- Terdapat jeda panjang >60 detik yang dipisahkan sebelum resampling.
- Data training Ridge setelah resampling grid 20 detik: 111 window, 12 fitur.
- Interval model: 20 detik.
- Horizon steps: 30, 60, 90 (10, 20, 30 menit).
- Label klasifikasi: aturan edukatif dari notebook; distribusi label {1: 203, 2: 2}.
- Pohon keputusan memiliki 3 node.
- Hasil ini merupakan model demonstrasi dengan dataset terbatas, bukan validasi lapangan menyeluruh.
