# Вариант 9. Параллельный решатель на IBM Polus

Проект сравнивает последовательную реализацию метода предобусловленных сопряжённых градиентов с OpenMP, MPI, MPI+OpenMP и MPI+CUDA.

[Итоговый отчёт (PDF)](report/variant-9-elisova-617.pdf)

| Каталог | Содержимое |
|---|---|
| [part1](part1/) | Общая вычислительная часть, последовательная и OpenMP-программы |
| [part2](part2/) | MPI-решатель и проверки разбиения области, оператора и поля решения |
| [part3](part3/) | Гибридный решатель MPI+OpenMP |
| [part4](part4/) | Решатель MPI+CUDA для одного и двух GPU и запуск итоговой серии |

### Проверка эталона

Из корня проекта выполните команду ниже. Для проверки нужны GNU Make, компилятор C++11 и Python 3.4 или новее.

```sh
make -C part4 reference
```

На сетке 80×80 при точности `1e-8` последовательный решатель выполняет 217 итераций. Тест сравнивает полученное поле с сохранённым [эталоном](results/reference-80x80/seq-80-80.dat).

Для проверки MPI выполните `make -C part2 check` в задании с четырьмя MPI-слотами. На Polus перед этим загрузите `module load SpectrumMPI` и задайте `export OMPI_CXX=g++`.

### MPI+CUDA на Polus

На входном узле из корня проекта соберите решатель для Tesla P100 и отправьте в очередь проверки на одном и двух GPU:

```sh
module load SpectrumMPI
cd part4
make ARCH=sm_60 HOST_COMP=mpicc
python3 benchmark_gpu.py --check-only --lsf-host polus-c4-ib.bmc.hpc.cs.msu.ru \
    --reference ../results/reference-80x80/seq-80-80.dat
```

Для повторения итоговых замеров из того же каталога выполните:

```sh
python3 -u final_series.py submit
```

Все шесть конфигураций выполняют 16 итераций на сетке 12800×19200. Для каждой конфигурации в [summary.tsv](results/polus-16/summary.tsv) приведены медианы трёх запусков, в [profiles.tsv](results/polus-16/profiles.tsv) — времена операций в отдельном запуске с профилированием.
