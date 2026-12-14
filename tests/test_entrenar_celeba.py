"""`entrenar_celeba.py`: el entrenamiento completo de CelebA (GSNR frente a TSNR) en un solo comando."""
import pytest

import entrenar_celeba as ec
import train as tr
from test_celeba import dataset  # noqa: F401  (fixture: CelebA en miniatura)


def small(dataset, out):
    return ["--out", str(out), "--set", f"data.root={dataset.as_posix()}", "data.size=16", "data.n_pool=12",
            "data.n_val=4", "model.base_channel=8", "train.batch_size=4", "train.epochs=1", "device=cpu"]


def test_plan_is_24_runs_ordered_by_seed():
    jobs = ec.plan()
    assert len(jobs) == 24 and len(set(jobs)) == 24
    first = jobs[:8]                                         # las 8 primeras: la comparación completa con la semilla 0
    assert {s for s, _, _ in first} == {0}
    assert {(t, m) for _, t, m in first} == {(t, m) for t in ec.TASKS for m in ec.METHODS}
    assert [s for s, _, _ in jobs[8::8]] == [1, 2] and jobs[0] == (0, "sr4_128", "G") and jobs[1] == (0, "sr4_128", "T2")
    assert set(ec.TASKS) == {p.stem for p in (tr.CONFIGS / "celeba").glob("*_128.yaml")}      # todas las tareas a 128
    assert ec.label((2, "cs_128", "T2")) == "compressed sensing 20 % · TSNR · semilla 2"
    assert len(ec.plan((0,), ("sr4_128",))) == 2


def test_runs_selects_how_many(tmp_path, capsys):
    assert ec.main(["--dry", "--runs", "8", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Plan: 8 corridas" in out and out.count("pendiente") == 8 and "Terminadas: 0 de 8" in out
    assert "8. pendiente  desenfoque · TSNR · semilla 0" in out and "semilla 1" not in out
    assert ec.main(["--dry", "--out", str(tmp_path)]) == 0
    assert "Plan: 24 corridas" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())                       # --dry no entrena ni crea nada
    for bad in (["--runs", "0"], ["--runs", "25"], ["--seeds", "0", "0"], ["--tasks", "sr4_64"], ["--methods", "GC"]):
        with pytest.raises(SystemExit):
            ec.main(["--dry", *bad])


def test_commands_train_with_resume_and_evaluate_both_ways(tmp_path):
    job = (1, "blur_128", "G")
    command = ec.train_command(job, tmp_path / "runs", ["train.epochs=5"])
    assert command[3:5] == [str(ec.ROOT / "train.py"), "--config"] and command[5].endswith("blur_128.yaml")
    assert command[6:] == ["--resume", "--set", "method=G", "train.seed=1", f"out={(tmp_path / 'runs').as_posix()}",
                           "train.epochs=5"]
    cfg = tr.load_config(command[5], command[8:])
    assert cfg["gsnr"]["p"] == 1.0 and cfg["data"]["size"] == 128                  # GSNR con su S entera, a 128
    # la carpeta donde se mira si la corrida está hecha es la que escribe train.py
    assert ec.run_folder(job, tmp_path / "runs", ["train.epochs=5"]) == tr.run_dir(cfg)
    assert tr.run_dir(cfg).parent == tmp_path / "runs" and not ec.finished(job, tmp_path / "runs")
    (_, one), (_, many) = ec.eval_commands("corridas", "informe")
    assert one[3:] == [str(ec.ROOT / "eval_images.py"), "--out", "corridas", "--report", "informe"]
    assert many[3:] == [str(ec.ROOT / "pnp_images.py"), "--out", "corridas", "--report", "informe"]      # 800 pasos
    assert ec.eval_commands("c", "i", iters=50, images=20)[1][1][-4:] == ["--iters", "50", "--images", "20"]


def test_trains_the_selected_runs_shows_each_and_resumes(dataset, tmp_path, capsys):  # noqa: F811
    args = ["--runs", "2", "--no-eval", *small(dataset, tmp_path / "runs")]
    assert ec.main(args) == 0
    out = capsys.readouterr().out
    assert "===== Corrida 1 de 2: super-resolución ×4 · GSNR · semilla 0 =====" in out
    assert "===== Corrida 2 de 2: super-resolución ×4 · TSNR · semilla 0 =====" in out
    assert "corrida 1 de 2 hecha en" in out and "quedan 1" in out and "Terminadas: 2 de 2" in out
    runs = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert len(runs) == 2 and runs[0].startswith("G_celeba_n16_") and runs[1].startswith("T2_celeba_n16_")
    assert all((tmp_path / "runs" / r / "summary.yaml").exists() for r in runs)
    # al repetir, lo hecho se salta; con más corridas, solo se entrenan las nuevas
    assert ec.main(args) == 0
    assert capsys.readouterr().out.count("ya terminada, se salta") == 2
    assert ec.main(["--dry", "--runs", "4", *small(dataset, tmp_path / "runs")]) == 0
    out = capsys.readouterr().out
    assert out.count("hecha  ") == 2 and out.count("pendiente") == 2 and "Terminadas: 2 de 4" in out


def test_a_failed_run_stops_and_says_which(tmp_path, capsys):
    code = ec.main(["--runs", "2", "--out", str(tmp_path / "runs"), "--set",
                    f"data.root={(tmp_path / 'no_existe').as_posix()}", "data.size=16", "device=cpu"])
    out = capsys.readouterr().out
    assert code == 1 and "La corrida 1 ha fallado" in out and "Terminadas: 0 de 2" in out
    assert "Corrida 2 de 2" not in out and "Evaluación" not in out          # ni sigue ni evalúa a medias
