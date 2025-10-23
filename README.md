# Hamiltonian & Lagrangian Neural Networks — Finansal Uygulamalar

Kısa: Bu repo, Hamiltonian Neural Networks (HNN) ve Lagrangian Neural Networks (LNN) ile klasik sıralı modellerin (LSTM, GRU, Transformer, Neural SDE) finansal zaman serilerindeki performansını karşılaştırmak ve ilgili deney protokollerini paylaşmak amacıyla hazırlanmıştır.

## İçindekiler

- `hnn_finance.py` — HNN tabanlı model ve yardımcı fonksiyonlar
- `lnn_finance.py` — LNN tabanlı model ve yardımcı fonksiyonlar
- `benchmark_framework.py` — Karşılaştırma ve değerlendirme altyapısı
- `run_demo.py` — Hızlı demo (örnek veri ile temel akış)
- `demo.md` — Demo çıktıları ve beklenen sonuçlar
- `experimental_protocol.md` — Deney tasarımı ve yeniden üretilebilirlik notları
- `comprehensive_financial_dataset.npz` — (opsiyonel) örnek dataset

## Hızlı Başlangıç

1. Python 3.8+ kullanın.
1. Bağımlılıkları kurun:

```bash
pip install -r requirements.txt
```

1. Demoyu çalıştırın:

```bash
python run_demo.py
```

1. Tam bir benchmark çalıştırmak için `benchmark_framework` örneği kullanın (aşağıda bir örnek verilmiştir).

## Örnek: Basit Benchmark

```python
from benchmark_framework import BenchmarkFramework, BenchmarkConfig
import numpy as np

config = BenchmarkConfig(
    sequence_length=50,
    prediction_horizon=5,
    state_dim=5,
    n_epochs=100
)

data = np.random.randn(1000, 5)  # yer tutucu veri

framework = BenchmarkFramework(config)
results = framework.run_benchmark(data, save_path='results/')
framework.visualize_results(results)
```

## Temel Bulgular (özet)

- HNN ve LNN, enerji koruma özellikleri sayesinde bazı mean-reverting ve fizik kaynaklı süreçlerde istikrarlı sonuçlar gösterir.
- Transformer tabanlı modeller, karmaşık rejim geçişleri ve uzun bağımlılıklar için rekabetçi performans sergiler.
- Hibrit yaklaşımlar (HNN/LNN + stokastik terimler, adaptif damping) genellikle daha dengeli sonuç verir.

Detaylı sonuçlar ve tablolar için `advanced_results/` klasörüne bakınız.

## Katkıda Bulunma

1. Fork yapın.
2. Yeni bir branch oluşturun: `git checkout -b feature/xxx`.
3. Değişiklikleri commit edin.
4. Push edip bir pull request açın.

## Lisans

MIT — akademik kullanım ve yeniden üretilebilir araştırma amaçlı.

---

Son güncelleme: Ekim 2025
