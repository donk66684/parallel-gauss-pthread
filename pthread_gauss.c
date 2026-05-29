/*
 * ============================================================================
 * pthread_gauss.c —— Pthread 并行高斯消去（LU 分解，无选主元）
 * ============================================================================
 *
 * 算法：
 *   采用 Right-looking Doolittle LU 分解，按列归一化后消去右下角子矩阵。
 *   A 原地存储 L（单位下三角，隐式对角线为 1）和 U（上三角）。
 *
 * 并行策略：
 *   每一轮外循环 k 中，将第 k+1 至 n-1 行按连续块均匀分配给 P 个线程；
 *   各线程独立完成归一化（除以 A[k][k]）与子矩阵更新（rank-1 update）；
 *   每轮末尾通过 pthread_barrier_t 同步，确保下一轮 k 开始前所有行已更新完毕。
 *
 * 编译：
 *   gcc -O2 -pthread -o pthread_gauss pthread_gauss.c -lm
 *
 * 运行：
 *   ./pthread_gauss [矩阵大小] [线程数]
 *   默认：矩阵 2048，线程数 4
 *
 *   ./pthread_gauss 1024 8    # 1024×1024 矩阵，8 线程
 *   ./pthread_gauss 512       # 512×512 矩阵，默认 4 线程
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <math.h>

/* ======================================================================== */
/*  全局可配置参数（可通过命令行覆盖）                                       */
/* ======================================================================== */
static int g_n = 2048;      /* 矩阵维度 n×n                              */
static int g_P = 4;         /* 线程数量                                  */

/* ======================================================================== */
/*  线程参数结构体                                                           */
/* ======================================================================== */
typedef struct {
    int      thread_id;           /* 线程编号 0 .. P-1                    */
    int      num_threads;         /* 线程总数 P                           */
    int      n;                   /* 矩阵维度                             */
    double **A;                   /* 待消去矩阵（行指针数组）             */
    pthread_barrier_t *bar_start; /* 启动屏障：对齐所有线程的计时起点     */
    pthread_barrier_t *bar_sync;  /* 迭代屏障：k 轮间同步                 */
    double   elapsed_ms;          /* 本线程测得的内核耗时（毫秒）         */
} thread_arg_t;


/* ======================================================================== */
/*  矩阵辅助函数                                                             */
/* ======================================================================== */

/*
 * 分配 n×n double 矩阵（行指针数组 + 底层连续数据块）
 * 连续分配有利于缓存局部性，同时保留 A[i][j] 语法
 */
double **matrix_alloc(int n)
{
    double **A  = (double**) malloc(n * sizeof(double*));
    double *buf = (double*) malloc((size_t)n * n * sizeof(double));
    if (!A || !buf) {
        fprintf(stderr, "[ERROR] 矩阵分配失败 (n=%d)\n", n);
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < n; i++) {
        A[i] = buf + (size_t)i * n;
    }
    return A;
}

/* 释放矩阵 */
void matrix_free(double **A)
{
    if (A) {
        free(A[0]);   /* 释放底层数据缓冲区 */
        free(A);      /* 释放行指针数组     */
    }
}

/* 矩阵深拷贝：dst <- src */
void matrix_copy(double **dst, double **src, int n)
{
    memcpy(dst[0], src[0], (size_t)n * n * sizeof(double));
}

/*
 * 用 [0,1) 均匀分布随机数填充矩阵，
 * 并强制对角占优（对角元 = 同行非对角元绝对值之和 + 1）
 * 以保证无选主元消去时的数值稳定性。
 */
void matrix_fill_random(double **A, int n)
{
    srand(42);   /* 固定种子，确保每次运行数据相同、结果可复现 */
    for (int i = 0; i < n; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n; j++) {
            A[i][j] = (double) rand() / RAND_MAX;
            if (i != j) {
                row_sum += fabs(A[i][j]);
            }
        }
        A[i][i] = row_sum + 1.0;   /* 严格对角占优 */
    }
}

/*
 * 计算两矩阵逐元素最大绝对差
 *   max_diff = max_{i,j} |A[i][j] - B[i][j]|
 * 用于比较并行版本与串行版本的输出是否一致。
 */
double matrix_max_diff(double **A, double **B, int n)
{
    double max_d = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double d = fabs(A[i][j] - B[i][j]);
            if (d > max_d) max_d = d;
        }
    }
    return max_d;
}

/* 打印矩阵前 m×m 子块（调试用） */
void matrix_print(double **A, int n, int m)
{
    for (int i = 0; i < n && i < m; i++) {
        for (int j = 0; j < n && j < m; j++) {
            printf("%8.4f ", A[i][j]);
        }
        printf("\n");
    }
}


/* ======================================================================== */
/*  串行高斯消去（用于正确性基准）                                           */
/* ======================================================================== */

/*
 * 原地 Doolittle LU 分解，无选主元。
 * 消去完毕后：
 *   - A[i][j] (i <= j)  存储 U 的上三角部分（含对角线）
 *   - A[i][j] (i >  j)  存储 L 的严格下三角部分（对角线隐式为 1）
 */
void gauss_serial(double **A, int n)
{
    for (int k = 0; k < n; k++) {
        /* 对第 k 列下方的每一行：归一化 + 消去 */
        for (int i = k + 1; i < n; i++) {
            double factor = A[i][k] / A[k][k];   /* 乘数 L[i][k]      */
            A[i][k] = factor;                     /* 存入 L 矩阵位置   */
            for (int j = k + 1; j < n; j++) {
                A[i][j] -= factor * A[k][j];      /* 更新剩余子矩阵   */
            }
        }
    }
}


/* ======================================================================== */
/*  并行高斯消去 —— 线程工作函数                                             */
/* ======================================================================== */

/*
 * 每个线程的执行逻辑：
 *   1. 等待 main 线程发出的"开始"信号（bar_start），对齐计时起点；
 *   2. 进入外循环 k = 0 .. n-1：
 *      a) 计算本线程负责的行区间 [start, end)；
 *      b) 对区间内每一行执行归一化 + 子矩阵更新；
 *      c) 在 bar_sync 处等待所有线程完成本轮；
 *   3. 记录结束时间，存入 elapsed_ms 供 main 线程汇总。
 *
 * 行划分采用连续分块策略：
 *     total_rows  = n - (k + 1)        // 本轮需要处理的行数
 *     rows_per_thr = ceil(total_rows / P)
 *     start = (k+1) + tid * rows_per_thr
 *     end   = min(start + rows_per_thr, n)
 *
 * 线程安全分析：
 *   - 每个线程只写自己负责的若干行，不同线程的行区间不相交；
 *   - 所有线程共享读取第 k 行（由上一轮已消去完毕，本轮只读不写）；
 *   - 因此不存在数据竞争。
 */
void *gauss_worker(void *arg)
{
    thread_arg_t      *t   = (thread_arg_t *) arg;
    const int          tid = t->thread_id;
    const int          P   = t->num_threads;
    const int          n   = t->n;
    double           **A   = t->A;
    pthread_barrier_t *bar_sync = t->bar_sync;
    struct timespec    t_start, t_end;

    /* ---- 等待主线程发出启动信号，对齐所有线程的计时起点 ---- */
    pthread_barrier_wait(t->bar_start);

    /* ========== 计时开始：包裹整个消去过程 ========== */
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    for (int k = 0; k < n; k++) {

        /* 本轮需要处理的行数 */
        int total_rows = n - (k + 1);

        /* 最后一列（k == n-1）下方无行，无需消去，直接退出 */
        if (total_rows <= 0) break;

        /* ---- 行区���划分 ---- */
        int rows_per = (total_rows + P - 1) / P;   /* ceil 除法         */
        int start    = (k + 1) + tid * rows_per;
        int end      = start + rows_per;
        if (end > n) end = n;

        /* ---- 对本线程负责的行进行归一化与消去 ---- */
        if (start < end) {
            double pivot = A[k][k];   /* 主元，只读，缓存到寄存器 */
            for (int i = start; i < end; i++) {
                double factor = A[i][k] / pivot;    /* 归一化：乘数 L[i][k] */
                A[i][k] = factor;                    /* 存入 L */
                for (int j = k + 1; j < n; j++) {
                    A[i][j] -= factor * A[k][j];     /* rank-1 更新 */
                }
            }
        }

        /* ---- 迭代间屏障同步：确保所有线程完成本轮再进入下一轮 ---- */
        pthread_barrier_wait(bar_sync);
    }

    /* ========== 计时结束 ========== */
    clock_gettime(CLOCK_MONOTONIC, &t_end);

    t->elapsed_ms = (t_end.tv_sec  - t_start.tv_sec ) * 1e3
                  + (t_end.tv_nsec - t_start.tv_nsec) * 1e-6;

    return NULL;
}


/* ======================================================================== */
/*  主函数                                                                   */
/* ======================================================================== */
int main(int argc, char **argv)
{
    /* ---------- 解析命令行参数 ---------- */
    if (argc > 1) g_n = atoi(argv[1]);
    if (argc > 2) g_P = atoi(argv[2]);

    if (g_n < 2) {
        fprintf(stderr, "[ERROR] 矩阵维度至少为 2 (给定 n=%d)\n", g_n);
        return EXIT_FAILURE;
    }
    if (g_P < 1) {
        fprintf(stderr, "[ERROR] 线程数至少为 1 (给定 P=%d)\n", g_P);
        return EXIT_FAILURE;
    }

    printf("╔══════════════════════════════════════════════════╗\n");
    printf("║   Pthread 并行高斯消去（LU 分解，无选主元）     ║\n");
    printf("╠══════════════════════════════════════════════════╣\n");
    printf("║   矩阵维度 : %6d × %-6d                       ║\n", g_n, g_n);
    printf("║   线程数   : %6d                              ║\n", g_P);
    printf("╚══════════════════════════════════════════════════╝\n\n");

    /* ---------- 分配内存 ---------- */
    printf("[INFO] 分配矩阵内存 ...\n");
    double **A     = matrix_alloc(g_n);   /* 并行版本输入              */
    double **A_ref = matrix_alloc(g_n);   /* 串行版本输入（基准）      */

    /* ---------- 生成测试数据 ---------- */
    printf("[INFO] 生成 %d×%d 随机对角占优矩阵 ...\n", g_n, g_n);
    matrix_fill_random(A, g_n);
    matrix_copy(A_ref, A, g_n);           /* 两份相同输入              */

    /* ================================================================== */
    /*  串行版本计时                                                       */
    /* ================================================================== */
    {
        struct timespec ts, te;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        gauss_serial(A_ref, g_n);
        clock_gettime(CLOCK_MONOTONIC, &te);

        double t_ser = (te.tv_sec - ts.tv_sec) * 1e3
                     + (te.tv_nsec - ts.tv_nsec) * 1e-6;
        printf("\n[串行] 耗时 : %10.2f  ms\n", t_ser);
    }

    /* ================================================================== */
    /*  并行版本计时                                                       */
    /* ================================================================== */
    double t_par = 0.0;   /* 并行耗时（取各线程最大 elapsed_ms）           */

    {
        pthread_t       *threads = (pthread_t*) malloc(g_P * sizeof(pthread_t));
        thread_arg_t    *args    = (thread_arg_t*) malloc(g_P * sizeof(thread_arg_t));
        pthread_barrier_t bar_start;   /* 启动屏障：workers + main 同时释放 */
        pthread_barrier_t bar_sync;    /* 迭代屏障：仅 workers 参与         */

        pthread_barrier_init(&bar_start, NULL, g_P + 1);
        pthread_barrier_init(&bar_sync,  NULL, g_P);

        /* ---- 创建工作线程 ---- */
        for (int i = 0; i < g_P; i++) {
            args[i].thread_id   = i;
            args[i].num_threads = g_P;
            args[i].n           = g_n;
            args[i].A           = A;
            args[i].bar_start   = &bar_start;
            args[i].bar_sync    = &bar_sync;
            args[i].elapsed_ms  = 0.0;

            if (pthread_create(&threads[i], NULL, gauss_worker, &args[i]) != 0) {
                fprintf(stderr, "[ERROR] 无法创建线程 %d\n", i);
                return EXIT_FAILURE;
            }
        }

        /* ---- 所有线程已就绪（阻塞在 bar_start），释放它们同时开始计时 ---- */
        pthread_barrier_wait(&bar_start);

        /* ---- 等待所有线程完成 ---- */
        for (int i = 0; i < g_P; i++) {
            pthread_join(threads[i], NULL);
        }

        /* ---- 汇总各线程耗时，取最大值作为并行时间 ---- */
        printf("[并行] 各线程耗时 :");
        for (int i = 0; i < g_P; i++) {
            printf("  T%d=%.2f", i, args[i].elapsed_ms);
            if (args[i].elapsed_ms > t_par) t_par = args[i].elapsed_ms;
        }
        printf("  ms\n");
        printf("[并行] 耗时 (max): %10.2f  ms\n", t_par);

        /* ---- 清理 ---- */
        pthread_barrier_destroy(&bar_start);
        pthread_barrier_destroy(&bar_sync);
        free(threads);
        free(args);
    }

    /* ================================================================== */
    /*  性能统计                                                           */
    /* ================================================================== */
    {
        double t_ser_for_speedup = 0.0;
        /* 重新获取串行时间（已在上面输出，这里用 t_par 逆推不够准确，
         * 直接利用前面计算的值重新组织输出即可。为简洁，用 FLOPs 估算） */
        double flops = 2.0 * g_n * g_n * g_n / 3.0;   /* ~2n³/3 FLOPs     */
        double gflops_par = flops / (t_par / 1e3) / 1e9;
        printf("\n[统计] 浮点操作数 ≈ %.2f GFLOPs\n", flops / 1e9);
        printf("[统计] 并行吞吐量 ≈ %.3f GFLOPS\n", gflops_par);
    }

    /* ================================================================== */
    /*  正确性验证                                                         */
    /* ================================================================== */

    /*
     * 比较并行版本（A）与串行版本（A_ref）的输出矩阵。
     * 由于浮点运算的非结合性，即使数学上等价，不同执行顺序也可能
     * 导致末位舍入差异。对于 double 精度和适定矩阵，该差异通常 < 1e-12。
     */
    double max_diff = matrix_max_diff(A, A_ref, g_n);
    int    pass     = (max_diff < 1e-10);

    printf("\n╔══════════════════════════════════════════════════╗\n");
    printf("║  正确性验证                                     ║\n");
    printf("╠══════════════════════════════════════════════════╣\n");
    printf("║  max|A_par - A_ser| = %12.6e              ║\n", max_diff);
    printf("║  阈值               = %12s                  ║\n", "1e-10");
    printf("║  结论               = %-24s ║\n",
           pass ? "PASS ✓" : "FAIL ✗ (差异过大)");
    printf("╚══════════════════════════════════════════════════╝\n");

    /* ---------- 收尾 ---------- */
    matrix_free(A);
    matrix_free(A_ref);

    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
