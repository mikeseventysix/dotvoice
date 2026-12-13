//! Выравнивание громкости источников до того, как звук уйдёт на Echo.
//!
//! Разовый замер: первое включение источника (станции, Spotify, голоса движка)
//! меряет его уровень — среднеквадратичный после фильтра высоких частот ~100 Гц
//! (грубая замена K-взвешивания LUFS), тихие блоки и пауз не считаются. Когда
//! набралось `measure_s` секунд звука, поправка выставляется один раз, плавно,
//! и запоминается по ключу. Дальше она постоянная: громкость внутри трека и от
//! трека к треку не «плавает». Подробности: docs/VOLUME.md.

use std::collections::HashMap;

use crate::media::RATE;
use crate::state::StateDir;

/// Замеренные поправки: ключ → усиление в дБ. Постоянные.
pub const STATE_FILE: &str = "levels.json";
/// Старая память (непрерывная подстройка до 10.12.2026): только догадка, с
/// какого усиления начинать, пока идёт замер.
const OLD_STATE_FILE: &str = "loudness.json";

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    /// Целевой уровень, дБ к полной шкале (RMS после фильтра).
    pub target_db: f32,
    pub max_boost_db: f32,
    pub max_cut_db: f32,
    /// Сколько звука (без пауз) мерить, с.
    pub measure_s: f32,
    /// Блоки тише этого не учитываются.
    pub gate_db: f32,
}

/// Музыка: радио, подкасты, Spotify. Около −16 дБ RMS ≈ −16…−18 LUFS.
pub const MUSIC: Profile = Profile {
    target_db: -16.0,
    max_boost_db: 9.0,
    max_cut_db: 12.0,
    measure_s: 60.0,
    gate_db: -45.0,
};

/// Голос ассистента: на 3 дБ тише музыки в PCM, Echo поднимает его на 6 дБ
/// (responseLevel = medium), итого голос примерно на 3 дБ громче музыки.
pub const VOICE: Profile = Profile {
    target_db: -19.0,
    max_boost_db: 12.0,
    max_cut_db: 12.0,
    measure_s: 4.0,
    gate_db: -45.0,
};

const BLOCK_S: f32 = 0.1;
/// Блоки тише среднего на столько не входят в замер (тихое вступление, речь
/// ведущего между песнями), как относительный порог LUFS.
const RELATIVE_GATE_DB: f32 = 10.0;

/// С чего начинает выравниватель.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    /// Уровень уже замерен: усиление постоянное, замера нет.
    Fixed(f32),
    /// Замера ещё не было: пока он идёт — это усиление.
    Guess(f32),
}

pub struct Leveler {
    p: Profile,
    block: usize,
    acc: f64,
    peak: f32,
    n: usize,
    hp_a: f32,
    hp_x: f32,
    hp_y: f32,
    /// Мощность (линейная, к 32768²) и пик каждого громкого блока замера;
    /// None — замер окончен или не нужен.
    blocks: Option<Vec<(f64, f32)>>,
    gain_db: f32,
    /// Плавное линейное усиление по сэмплам.
    g: f32,
    /// Скорость, с которой `g` идёт к цели (доля за сэмпл).
    k: f32,
    /// Замер только что закончился: поправку пора запомнить.
    fresh: bool,
    input_db: Option<f32>,
}

impl Leveler {
    pub fn new(p: Profile, start: Start) -> Self {
        let (gain_db, blocks) = match start {
            Start::Fixed(g) => (g, None),
            Start::Guess(g) => (g, Some(Vec::new())),
        };
        let gain_db = gain_db.clamp(-p.max_cut_db, p.max_boost_db);
        let rc = 1.0 / (2.0 * std::f32::consts::PI * 100.0);
        let dt = 1.0 / RATE as f32;
        Self {
            p,
            block: (RATE as f32 * BLOCK_S) as usize,
            acc: 0.0,
            peak: 0.0,
            n: 0,
            hp_a: rc / (rc + dt),
            hp_x: 0.0,
            hp_y: 0.0,
            blocks,
            gain_db,
            g: db_to_lin(gain_db),
            k: 1.0 / (0.05 * RATE as f32),
            fresh: false,
            input_db: None,
        }
    }

    /// Текущее усиление, дБ.
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// Замеренный уровень входа, дБ (None — замера не было или он не окончен).
    pub fn input_db(&self) -> Option<f32> {
        self.input_db
    }

    /// Поправка, если замер только что закончился (один раз): её пора запомнить.
    pub fn take_fixed(&mut self) -> Option<f32> {
        std::mem::take(&mut self.fresh).then_some(self.gain_db)
    }

    pub fn process(&mut self, pcm: &mut [i16]) {
        let mut target_g = db_to_lin(self.gain_db);
        for s in pcm.iter_mut() {
            let x = *s as f32;
            if self.blocks.is_some() {
                self.hp_y = self.hp_a * (self.hp_y + x - self.hp_x);
                self.hp_x = x;
                self.acc += (self.hp_y as f64).powi(2);
                self.peak = self.peak.max(x.abs());
                self.n += 1;
                if self.n >= self.block {
                    self.end_block();
                    target_g = db_to_lin(self.gain_db);
                }
            }
            self.g += (target_g - self.g) * self.k;
            *s = soft_clip(x * self.g);
        }
    }

    fn end_block(&mut self) {
        let p = self.acc / self.n as f64 / (32768.0f64 * 32768.0);
        let peak = std::mem::take(&mut self.peak);
        self.acc = 0.0;
        self.n = 0;
        if db(p) < self.p.gate_db {
            return;
        }
        let Some(blocks) = self.blocks.as_mut() else {
            return;
        };
        blocks.push((p, peak));
        if (blocks.len() as f32) * BLOCK_S < self.p.measure_s {
            return;
        }
        let blocks = self.blocks.take().unwrap();
        let mean = blocks.iter().map(|b| b.0).sum::<f64>() / blocks.len() as f64;
        let floor = db(mean) - RELATIVE_GATE_DB;
        let loud: Vec<_> = blocks.iter().filter(|b| db(b.0) >= floor).collect();
        let level = db(loud.iter().map(|b| b.0).sum::<f64>() / loud.len() as f64);
        // Пики: усиление не больше, чем помещается у 95 % блоков (остальное
        // мягко ограничит soft_clip).
        let mut peaks: Vec<f32> = loud.iter().map(|b| b.1).collect();
        peaks.sort_by(f32::total_cmp);
        let p95 = peaks[(peaks.len() * 95 / 100).min(peaks.len() - 1)].max(1.0);
        let room = 20.0 * (32_767.0 / p95).log10();
        self.gain_db = (self.p.target_db - level)
            .min(room)
            .clamp(-self.p.max_cut_db, self.p.max_boost_db);
        self.input_db = Some(level);
        self.fresh = true;
        // Один переход к замеренному уровню, плавно, за ~1 с.
        self.k = 1.0 / RATE as f32;
    }
}

fn db(p: f64) -> f32 {
    (10.0 * p.max(1e-12).log10()) as f32
}

fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Мягкое ограничение выше −1 дБ: без жёсткого среза на редких пиках.
fn soft_clip(y: f32) -> i16 {
    const KNEE: f32 = 29_000.0;
    const MAX: f32 = 32_767.0;
    let a = y.abs();
    let out = if a <= KNEE {
        a
    } else {
        let over = (a - KNEE) / (MAX - KNEE);
        KNEE + (MAX - KNEE) * (over / (1.0 + over))
    };
    (out.copysign(y)).round().clamp(-32_768.0, MAX) as i16
}

fn load(state: &StateDir, file: &str, key: &str) -> Option<f32> {
    state
        .load::<HashMap<String, f32>>(file)
        .get(key)
        .copied()
        .filter(|g| g.is_finite())
}

/// С чего начать источник: замеренная поправка, иначе догадка из старой памяти.
pub fn start(state: &StateDir, key: &str) -> Start {
    match load(state, STATE_FILE, key) {
        Some(g) => Start::Fixed(g),
        None => Start::Guess(load(state, OLD_STATE_FILE, key).unwrap_or(0.0)),
    }
}

/// Замеренная поправка для ключа.
pub fn remembered(state: &StateDir, key: &str) -> Option<f32> {
    load(state, STATE_FILE, key)
}

/// Запомнить замеренную поправку (до 500 ключей, лишние — по алфавиту).
/// Чтобы перемерить источник, удалите его ключ из `levels.json`.
pub fn remember(state: &StateDir, key: &str, gain_db: f32) {
    // Радио и подкаст могут закончить замер одновременно.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = state.load::<HashMap<String, f32>>(STATE_FILE);
    m.insert(key.to_string(), (gain_db * 10.0).round() / 10.0);
    while m.len() > 500 {
        let k = m.keys().next().cloned().unwrap();
        m.remove(&k);
    }
    state.save(STATE_FILE, &m);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(amp: f32, secs: f32) -> Vec<i16> {
        let n = (RATE as f32 * secs) as usize;
        (0..n)
            .map(|i| (amp * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin()) as i16)
            .collect()
    }

    fn rms_db(x: &[i16]) -> f32 {
        let p: f64 = x.iter().map(|&s| (s as f64).powi(2)).sum::<f64>() / x.len() as f64;
        (10.0 * (p / (32768.0 * 32768.0)).log10()) as f32
    }

    /// Прогнать звук секундами; вернуть последнюю секунду на выходе.
    fn feed(l: &mut Leveler, amp: f32, secs: usize) -> Vec<i16> {
        let mut out = Vec::new();
        for _ in 0..secs {
            out = tone(amp, 1.0);
            l.process(&mut out);
        }
        out
    }

    #[test]
    fn measures_once_then_keeps_the_gain() {
        // Громкий поток (−9 дБ RMS): за минуту замер, поправка около −7 дБ.
        let mut l = Leveler::new(MUSIC, Start::Guess(0.0));
        let out = feed(&mut l, 0.5 * 32767.0, 30);
        assert_eq!(l.gain_db(), 0.0, "во время замера усиление не трогается");
        assert!(l.take_fixed().is_none());
        let out2 = feed(&mut l, 0.5 * 32767.0, 35);
        let g = l.take_fixed().expect("замер не закончился");
        assert!((g + 7.0).abs() < 1.0, "{g}");
        assert!(l.take_fixed().is_none(), "поправка отдаётся один раз");
        assert!((rms_db(&out2) - MUSIC.target_db).abs() < 1.0, "{}", rms_db(&out2));
        assert!(rms_db(&out) > -10.0);
        // Тихий кусок потом не поднимается: громкость не плавает.
        let quiet = feed(&mut l, 0.125 * 32767.0, 20);
        assert_eq!(l.gain_db(), g);
        assert!((rms_db(&quiet) - (-21.0 + g)).abs() < 1.0, "{}", rms_db(&quiet));
    }

    #[test]
    fn fixed_gain_never_moves() {
        let mut l = Leveler::new(MUSIC, Start::Fixed(-7.0));
        let head = feed(&mut l, 0.5 * 32767.0, 1);
        assert!((rms_db(&head[RATE as usize / 4..]) - MUSIC.target_db).abs() < 1.0);
        feed(&mut l, 0.05 * 32767.0, 90);
        assert_eq!(l.gain_db(), -7.0);
        assert!(l.take_fixed().is_none());
    }

    #[test]
    fn silence_is_not_measured() {
        let mut l = Leveler::new(MUSIC, Start::Guess(-5.0));
        let mut z = vec![0i16; RATE as usize * 120];
        l.process(&mut z);
        assert_eq!(l.gain_db(), -5.0);
        assert!(l.take_fixed().is_none());
        assert!(z.iter().all(|&s| s == 0));
    }

    #[test]
    fn quiet_intro_does_not_set_the_level() {
        // 20 с тихого вступления (−35 дБ) и 45 с музыки (−9 дБ): мерится музыка.
        let mut l = Leveler::new(MUSIC, Start::Guess(0.0));
        feed(&mut l, 0.025 * 32767.0, 20);
        feed(&mut l, 0.5 * 32767.0, 45);
        let g = l.take_fixed().expect("замер");
        assert!((g + 7.0).abs() < 1.0, "{g}");
    }

    #[test]
    fn peaks_limit_the_boost() {
        // Тихий тон (−24 дБ RMS просит +8 дБ) с щелчком почти полной шкалы в
        // каждом блоке: подъём упирается в пики.
        let mut l = Leveler::new(MUSIC, Start::Guess(0.0));
        let block = (RATE as f32 * BLOCK_S) as usize;
        for _ in 0..70 {
            let mut b = tone(0.09 * 32767.0, 1.0);
            for i in (0..b.len()).step_by(block) {
                b[i] = 30_000;
            }
            l.process(&mut b);
        }
        let g = l.take_fixed().expect("замер");
        assert!(g < 1.0, "{g}");
    }

    #[test]
    fn voice_measures_fast() {
        let mut l = Leveler::new(VOICE, Start::Guess(0.0));
        let out = feed(&mut l, 0.06 * 32767.0, 8); // около −27 дБ RMS
        let g = l.take_fixed().expect("замер голоса");
        assert!((g - 8.0).abs() < 1.0, "{g}");
        assert!((rms_db(&out) - VOICE.target_db).abs() < 1.5, "{}", rms_db(&out));
    }

    #[test]
    fn start_prefers_the_measured_level() {
        let dir = std::env::temp_dir().join(format!("dv-loud-{}", std::process::id()));
        let st = StateDir::new(&dir).unwrap();
        assert_eq!(start(&st, "radio:A"), Start::Guess(0.0));
        let mut old = HashMap::new();
        old.insert("radio:A".to_string(), -3.0f32);
        st.save(OLD_STATE_FILE, &old);
        assert_eq!(start(&st, "radio:A"), Start::Guess(-3.0));
        remember(&st, "radio:A", -4.2);
        assert_eq!(start(&st, "radio:A"), Start::Fixed(-4.2));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
