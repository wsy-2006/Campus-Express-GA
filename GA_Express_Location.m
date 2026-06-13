%% 校园快递驿站选址优化 - 连续遗传算法（完整单文件版）
% 决策变量: (x, y) 驿站坐标
% 目标: 最小化加权距离和
% 包含精英保留策略 + 20次独立运行 + 绘图

clear; clc; close all;
tic;

%% ==================== 问题数据 ====================
points = [5, 12, 120;
          10, 25, 180;
          15, 8, 100;
          18, 20, 150;
          22, 5, 80;
          25, 18, 160;
          30, 10, 140;
          32, 28, 110;
          38, 15, 170;
          42, 25, 190];

x_i = points(:, 1);
y_i = points(:, 2);
w_i = points(:, 3);

% 搜索范围
x_min = 0; x_max = 50;
y_min = 0; y_max = 30;

%% ==================== 算法参数 ====================
N = 100;        % 种群规模
E = 10;         % 精英个数
k_tour = 2;     % 锦标赛规模
eta_c = 2;      % SBX交叉分布指数
p_m = 0.1;      % 变异概率
sigma_m = [5, 3];   % 高斯变异步长
max_stagnation = 50;    % 最大停滞代数
epsilon = 0.001;        % 改进阈值
max_gen = 1000;         % 最大迭代次数
num_runs = 20;          % 独立运行次数

%% ==================== 主循环 ====================
best_solutions = zeros(num_runs, 2);
best_obj_vals = zeros(num_runs, 1);
all_convergence = cell(num_runs, 1);

for run = 1:num_runs
    fprintf('正在进行第 %d/%d 次运行...\n', run, num_runs);
    rng('shuffle');
    
    % ---------- 1. 初始化 ----------
    population = [x_min + (x_max - x_min) * rand(N, 1), ...
                  y_min + (y_max - y_min) * rand(N, 1)];
    
    % 适应度 = -目标函数值
    fitness = zeros(N, 1);
    for i = 1:N
        fitness(i) = -sum(w_i .* sqrt((population(i,1)-x_i).^2 + (population(i,2)-y_i).^2));
    end
    
    % 记录收敛
    best_history = zeros(max_gen, 1);
    avg_history = zeros(max_gen, 1);
    stagnation = 0;
    prev_best = -inf;
    
    % ---------- 2. 进化循环 ----------
    for gen = 1:max_gen
        % 精英保存
        [sorted_fit, idx] = sort(fitness, 'descend');
        elites = population(idx(1:E), :);
        
        % 锦标赛选择
        n_offspring = N - E;
        parents = zeros(n_offspring, 2);
        for i = 1:n_offspring
            cand = randi(N, k_tour, 1);
            [~, best_cand] = max(fitness(cand));
            parents(i, :) = population(cand(best_cand), :);
        end
        
        % SBX交叉
        offspring = zeros(n_offspring, 2);
        shuffle_idx = randperm(n_offspring);
        parents = parents(shuffle_idx, :);
        for i = 1:2:n_offspring-1
            p1 = parents(i, :);
            p2 = parents(i+1, :);
            for d = 1:2
                u = rand();
                if u <= 0.5
                    beta = (2*u)^(1/(eta_c+1));
                else
                    beta = (1/(2*(1-u)))^(1/(eta_c+1));
                end
                c1(d) = 0.5*((1+beta)*p1(d) + (1-beta)*p2(d));
                c2(d) = 0.5*((1-beta)*p1(d) + (1+beta)*p2(d));
            end
            c1(1) = max(x_min, min(x_max, c1(1)));
            c1(2) = max(y_min, min(y_max, c1(2)));
            c2(1) = max(x_min, min(x_max, c2(1)));
            c2(2) = max(y_min, min(y_max, c2(2)));
            offspring(i, :) = c1;
            offspring(i+1, :) = c2;
        end
        
        % 高斯变异
        for i = 1:n_offspring
            if rand() < p_m
                offspring(i,1) = max(x_min, min(x_max, offspring(i,1) + sigma_m(1)*randn()));
                offspring(i,2) = max(y_min, min(y_max, offspring(i,2) + sigma_m(2)*randn()));
            end
        end
        
        % 评估子代
        off_fit = zeros(n_offspring, 1);
        for i = 1:n_offspring
            off_fit(i) = -sum(w_i .* sqrt((offspring(i,1)-x_i).^2 + (offspring(i,2)-y_i).^2));
        end
        
        % 合并精英与子代
        new_pop = [elites; offspring];
        new_fit = [sorted_fit(1:E); off_fit];
        [new_fit, new_idx] = sort(new_fit, 'descend');
        population = new_pop(new_idx(1:N), :);
        fitness = new_fit(1:N);
        
        % 记录
        best_history(gen) = fitness(1);
        avg_history(gen) = mean(fitness);
        
        % 停滞判断
        if gen > 1
            if abs(fitness(1) - prev_best) / abs(prev_best) < epsilon
                stagnation = stagnation + 1;
            else
                stagnation = 0;
            end
        end
        prev_best = fitness(1);
        
        if stagnation >= max_stagnation
            best_history = best_history(1:gen);
            avg_history = avg_history(1:gen);
            break;
        end
    end
    
    % 保存结果
    best_solutions(run, :) = population(1, :);
    best_obj_vals(run) = -fitness(1);
    all_convergence{run} = struct('best', -best_history, 'avg', -avg_history);
end

%% ==================== 结果统计 ====================
fprintf('\n========== 20次运行结果统计 ==========\n');
fprintf('最优目标函数值: %.4f\n', min(best_obj_vals));
fprintf('平均目标函数值: %.4f\n', mean(best_obj_vals));
fprintf('标准差: %.4f\n', std(best_obj_vals));
[~, best_idx] = min(best_obj_vals);
fprintf('最优坐标: (%.4f, %.4f)\n', best_solutions(best_idx,1), best_solutions(best_idx,2));

fprintf('\n详细结果:\n');
fprintf('Run\tX\t\tY\t\t目标值\n');
for i = 1:num_runs
    fprintf('%d\t%.4f\t%.4f\t%.4f\n', i, best_solutions(i,1), best_solutions(i,2), best_obj_vals(i));
end

%% ==================== 绘图 ====================
% 图1: 收敛曲线
figure(1);
conv = all_convergence{end};
plot(1:length(conv.best), conv.best, 'b-', 'LineWidth', 1.5); hold on;
plot(1:length(conv.avg), conv.avg, 'r--', 'LineWidth', 1.5);
xlabel('迭代代数'); ylabel('加权距离');
title('遗传算法收敛曲线');
legend('最优值', '平均值'); grid on;

% 图2: 最优驿站位置
figure(2);
plot(x_i, y_i, 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r'); hold on;
plot(best_solutions(best_idx,1), best_solutions(best_idx,2), 'b*', 'MarkerSize', 15, 'LineWidth', 2);
for i = 1:10
    text(x_i(i)+0.5, y_i(i)+0.5, sprintf('%d', i), 'FontSize', 10);
end
xlabel('X坐标'); ylabel('Y坐标');
title('最优驿站位置与需求点分布');
legend('需求点', '最优驿站'); axis([0 50 0 30]); grid on;

% 图3: 箱线图
figure(3);
boxplot(best_obj_vals);
ylabel('目标函数值'); title('20次独立运行结果分布'); grid on;

toc;
fprintf('\n程序运行完成！\n');