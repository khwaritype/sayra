import type {
  FuturePhaseSpec,
  LanguageOption,
  NavigationTab,
} from '../types/sayra';

export const SUPPORTED_LANGUAGES: LanguageOption[] = [
  {
    code: 'id',
    name: 'Bahasa Indonesia',
    nativeLabel: 'Indonesia',
    regionHint: 'Target bahasa utama untuk Phase 5 (Whisper lokal)',
  },
  {
    code: 'en',
    name: 'English',
    nativeLabel: 'English (Global)',
    regionHint: 'Target bahasa Inggris untuk Phase 5 (Whisper lokal)',
  },
  {
    code: 'ms',
    name: 'Bahasa Melayu',
    nativeLabel: 'Melayu',
    regionHint: 'Target bahasa Melayu untuk Phase 5 (Whisper lokal)',
  },
];

// Used only when user manually clicks "Uji Kalimat" in the preview panel
export const PREVIEW_SAMPLE_SENTENCES: Record<LanguageOption['code'], string[]> =
  {
    id: [
      'Halo semuanya, selamat datang di live hari ini!',
      'Suara saya sudah terdengar jelas ya teman-teman?',
      'Contoh tampilan subtitle untuk broadcast overlay 16:9.',
    ],
    en: [
      'Hey everyone, welcome back to the live stream!',
      'Can you hear my audio loud and clear in the chat?',
      'Sample caption layout for the 16:9 broadcast overlay.',
    ],
    ms: [
      'Hai semua, selamat datang ke siaran langsung hari ini!',
      'Suara saya jelas tak di ruangan komen?',
      'Contoh paparan sari kata untuk siaran langsung 16:9.',
    ],
  };

export interface NavItemConfig {
  id: NavigationTab;
  label: string;
}

export const SIDEBAR_NAV_ITEMS: NavItemConfig[] = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'captions', label: 'Captions' },
  { id: 'styles', label: 'Styles' },
  { id: 'audio', label: 'Audio' },
  { id: 'ai', label: 'AI' },
  { id: 'obs', label: 'OBS' },
  { id: 'tiktok', label: 'TikTok' },
  { id: 'settings', label: 'Settings' },
];

export const FUTURE_PHASE_SPECS: Record<
  Exclude<NavigationTab, 'dashboard'>,
  FuturePhaseSpec
> = {
  captions: {
    tab: 'captions',
    title: 'Captions & Timing',
    phaseNumber: 3,
    summary:
      'Pengaturan logika partial/final transcript, batas baris, dan durasi tampil subtitle.',
    plannedItems: [
      'Stabilisasi kata partial agar tidak berkedip saat host berbicara cepat',
      'Pengaturan maksimal baris (1–3 baris) dan panjang karakter per baris',
      'Auto-hide timer saat mikrofon hening',
    ],
  },
  styles: {
    tab: 'styles',
    title: 'Subtitle Styles & Presets',
    phaseNumber: 4,
    summary:
      'Kustomisasi font, warna, outline, shadow, posisi overlay, dan preset siap pakai.',
    plannedItems: [
      'Preset bawaan: Sayra Classic, Sayra Bold, TikTok, Minimal, Gaming, Karaoke',
      'Pengaturan ukuran huruf, ketebalan, latar kotak, dan transparansi',
      'Simpan dan duplikasi custom preset milik creator',
    ],
  },
  audio: {
    tab: 'audio',
    title: 'Audio Processing & VAD',
    phaseNumber: 4,
    summary:
      'Resampling 16 kHz mono, noise gate, dan Voice Activity Detection untuk AI STT.',
    plannedItems: [
      'Resampling otomatis dari sample rate native perangkat ke 16 kHz mono',
      'Silero VAD untuk memisahkan ucapan aktif dan jeda hening',
      'Gain trim dan filter noise ringan sebelum masuk ke engine Whisper',
    ],
  },
  ai: {
    tab: 'ai',
    title: 'Local AI & Model Manager',
    phaseNumber: 5,
    summary:
      'Integrasi Whisper / faster-whisper lokal, manajemen model, dan deteksi GPU.',
    plannedItems: [
      'Deteksi CPU, RAM, dan GPU NVIDIA (VRAM) secara otomatis',
      'Download, hapus, dan pilih model default (Base, Small, Medium)',
      'Inferensi lokal offline tanpa mengirim audio ke internet',
    ],
  },
  obs: {
    tab: 'obs',
    title: 'OBS Studio Integration',
    phaseNumber: 7,
    summary:
      'Koneksi lokal Browser Source dan integrasi otomatis melalui OBS WebSocket.',
    plannedItems: [
      'URL overlay transparan lokal (127.0.0.1:38421) untuk OBS Browser Source',
      'Tombol satu klik "Add Sayra to OBS" pada scene yang aktif',
      'Deteksi status koneksi OBS Studio dan panduan otomatis jika belum aktif',
    ],
  },
  tiktok: {
    tab: 'tiktok',
    title: 'TikTok LIVE Studio & HTTPS Tunnel',
    phaseNumber: 8,
    summary:
      'Penyediaan endpoint HTTPS otomatis melalui Cloudflare Tunnel tanpa konfigurasi manual.',
    plannedItems: [
      'Manajemen proses cloudflared otomatis di balik layar',
      'Pembuatan URL HTTPS aman dengan session token',
      'Tombol satu klik Copy HTTPS Overlay URL untuk Web Source TikTok',
    ],
  },
  settings: {
    tab: 'settings',
    title: 'Settings & Diagnostics',
    phaseNumber: 9,
    summary:
      'Konfigurasi umum aplikasi, log internal, dan alat diagnostik terstruktur.',
    plannedItems: [
      'Log terpisah per modul (sayra, audio, stt, overlay, cloudflare)',
      'Penerjemah pesan error ke bahasa yang mudah dipahami creator',
      'Ekspor paket diagnostik aman tanpa menyertakan rekaman suara',
    ],
  },
};
