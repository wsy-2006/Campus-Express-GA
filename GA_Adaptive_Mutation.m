%% 对比实验：固定变异 vs 自适应变异策略
% 基线：固定变异概率 p_m = 0.1
% 改进：自适应变异概率（基于种群多样性）
% 两种算法均保留精英策略

clear; clc; close all;
tic;

%% 问题数据
points = [5,12,120; 10,25,180; 15,8,100; 18,20,150; 22,5,80;
          25,18,160; 30,10,140; 32,28,110; 38,15,170; 42,25,190];
x_i = points(:,1); y_i = points(:,2); w_i = points(:,3);

x_min = 0; x_max = 50;
y_min = 0; y_max = 30;

%% 算法参数
N = 100; E = 10; k_tour = 2; eta_c = 2; sigma_m = [5, 3];
max_stagnation = 50; epsilon = 0.001; max_gen = 500; num_runs = 20;

p_m_fixed = 0.1;                    % 固定变异概率
p_m_base = 0.1; p_m_min = 0.05; p_m_max = 0.3;  % 自适应变异参数

obj_func = @(x,y) sum(w_i .* sqrt((x - x_i).^2 + (y - y_i).^2));

%% 实验1：固定变异概率
fprintf('实验1：固定变异概率 (p_m = %.2f)\n', p_m_fixed);
results_fixed = zeros(num_runs, 3);
conv_history_fixed = cell(num_runs, 1);

for run = 1:num_runs
    fprintf('  第 %d/%d 次运行...\n', run, num_runs);
    rng('shuffle');
    
    population = [x_min + (x_max - x_min) * rand(N, 1), ...
                  y_min + (y_max - y_min) * rand(N, 1)];
    
    fitness = zeros(N, 1);
    for i = 1:N
        fitness(i) = -obj_func(population(i,1), population(i,2));
    end
    
    best_history = zeros(max_gen, 1);
    stagnation = 0;
    prev_best = -inf;
    
    for gen = 1:max_gen
        [sorted_fit, idx] = sort(fitness, 'descend');
        elites = population(idx(1:E), :);
        
        n_offspring = N - E;
        parents = zeros(n_offspring, 2);
        for i = 1:n_offspring
            cand = randi(N, k_tour, 1);
            [~, best_cand] = max(fitness(cand));
            parents(i, :) = population(cand(best_cand), :);
        end
        
        offspring = zeros(n_offspring, 2);
        shuffle_idx = randperm(n_offspring);
        parents = parents(shuffle_idx, :);
        for i = 1:2:n_offspring-1
            p1 = parents(i, :); p2 = parents(i+1, :);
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
        
        for i = 1:n_offspring
            if rand() < p_m_fixed
                offspring(i,1) = max(x_min, min(x_max, offspring(i,1) + sigma_m(1)*randn()));
                offspring(i,2) = max(y_min, min(y_max, offspring(i,2) + sigma_m(2)*randn()));
            end
        end
        
        off_fit = zeros(n_offspring, 1);
        for i = 1:n_offspring
            off_fit(i) = -obj_func(offspring(i,1), offspring(i,2));
        end
        
        new_pop = [elites; offspring];
        new_fit = [sorted_fit(1:E); off_fit];
        [new_fit, new_idx] = sort(new_fit, 'descend');
        population = new_pop(new_idx(1:N), :);
        fitness = new_fit(1:N);
        
        best_history(gen) = -fitness(1);
        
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
            break;
        end
    end
    
    results_fixed(run, :) = [population(1,1), population(1,2), -fitness(1)];
    conv_history_fixed{run} = best_history;
end

%% 实验2：自适应变异概率
fprintf('\n实验2：自适应变异概率\n');
results_adaptive = zeros(num_runs, 3);
conv_history_adaptive = cell(num_runs, 1);
p_m_record = cell(num_runs, 1);

for run = 1:num_runs
    fprintf('  第 %d/%d 次运行...\n', run, num_runs);
    rng('shuffle');
    
    population = [x_min + (x_max - x_min) * rand(N, 1), ...
                  y_min + (y_max - y_min) * rand(N, 1)];
    
    fitness = zeros(N, 1);
    for i = 1:N
        fitness(i) = -obj_func(population(i,1), population(i,2));
    end
    
    best_history = zeros(max_gen, 1);
    p_m_history = zeros(max_gen, 1);
    stagnation = 0;
    prev_best = -inf;
    
    for gen = 1:max_gen
        diversity = std(population(:,1)) + std(population(:,2));
        max_diversity = (x_max - x_min)/2 + (y_max - y_min)/2;
        diversity_ratio = diversity / max_diversity;
        p_m_adaptive = p_m_base * (1 + (1 - diversity_ratio));
        p_m_adaptive = max(p_m_min, min(p_m_max, p_m_adaptive));
        p_m_history(gen) = p_m_adaptive;
        
        [sorted_fit, idx] = sort(fitness, 'descend');
        elites = population(idx(1:E), :);
        
        n_offspring = N - E;
        parents = zeros(n_offspring, 2);
        for i = 1:n_offspring
            cand = randi(N, k_tour, 1);
            [~, best_cand] = max(fitness(cand));
            parents(i, :) = population(cand(best_cand), :);
        end
        
        offspring = zeros(n_offspring, 2);
        shuffle_idx = randperm(n_offspring);
        parents = parents(shuffle_idx, :);
        for i = 1:2:n_offspring-1
            p1 = parents(i, :); p2 = parents(i+1, :);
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
        
        for i = 1:n_offspring
            if rand() < p_m_adaptive
                offspring(i,1) = max(x_min, min(x_max, offspring(i,1) + sigma_m(1)*randn()));
                offspring(i,2) = max(y_min, min(y_max, offspring(i,2) + sigma_m(2)*randn()));
            end
        end
        
        off_fit = zeros(n_offspring, 1);
        for i = 1:n_offspring
            off_fit(i) = -obj_func(offspring(i,1), offspring(i,2));
        end
        
        new_pop = [elites; offspring];
        new_fit = [sorted_fit(1:E); off_fit];
        [new_fit, new_idx] = sort(new_fit, 'descend');
        population = new_pop(new_idx(1:N), :);
        fitness = new_fit(1:N);
        
        best_history(gen) = -fitness(1);
        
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
            p_m_history = p_m_history(1:gen);
            break;
        end
    end
    
    results_adaptive(run, :) = [population(1,1), population(1,2), -fitness(1)];
    conv_history_adaptive{run} = best_history;
    p_m_record{run} = p_m_history;
end

%% 结果统计与对比
fprintf('\n对比结果汇总\n');
fprintf('指标\t\t\t固定变异\t\t自适应变异\n');
fprintf('最优目标函数值\t\t%.4f\t\t%.4f\n', ...
    min(results_fixed(:,3)), min(results_adaptive(:,3)));
fprintf('平均目标函数值\t\t%.4f\t\t%.4f\n', ...
    mean(results_fixed(:,3)), mean(results_adaptive(:,3)));
fprintf('标准差\t\t\t%.4f\t\t%.4f\n', ...
    std(results_fixed(:,3)), std(results_adaptive(:,3)));
fprintf('平均收敛代数\t\t%.1f\t\t%.1f\n', ...
    mean(cellfun(@length, conv_history_fixed)), ...
    mean(cellfun(@length, conv_history_adaptive)));

%% 保存结果
ComparisonTable = table(...
    [min(results_fixed(:,3)); mean(results_fixed(:,3)); std(results_fixed(:,3)); mean(cellfun(@length, conv_history_fixed))], ...
    [min(results_adaptive(:,3)); mean(results_adaptive(:,3)); std(results_adaptive(:,3)); mean(cellfun(@length, conv_history_adaptive))], ...
    'RowNames', {'最优目标值', '平均目标值', '标准差', '平均收敛代数'}, ...
    'VariableNames', {'固定变异', '自适应变异'});

disp(ComparisonTable);

%% 绘图
if ~exist('GA_Results', 'dir')
    mkdir('GA_Results');
end

figure(1); clf;
plot(conv_history_fixed{end}, 'b-', 'LineWidth', 1.5); hold on;
plot(conv_history_adaptive{end}, 'r--', 'LineWidth', 1.5);
xlabel('迭代代数'); ylabel('目标函数值');
title('收敛曲线对比');
legend('固定变异', '自适应变异'); grid on;
saveas(gcf, 'GA_Results/收敛曲线对比.png');

figure(2); clf;
plot(p_m_record{end}, 'g-', 'LineWidth', 1.5);
xlabel('迭代代数'); ylabel('变异概率');
title('自适应变异概率变化曲线');
ylim([0, 0.35]); grid on;
saveas(gcf, 'GA_Results/自适应变异概率曲线.png');


writetable(ComparisonTable, 'GA_Results/改进对比结果.csv', 'WriteRowNames', true, 'Encoding', 'UTF-8');

T_fixed = table((1:num_runs)', results_fixed(:,1), results_fixed(:,2), results_fixed(:,3), ...
    'VariableNames', {'运行次数', 'X坐标', 'Y坐标', '目标值'});
writetable(T_fixed, 'GA_Results/固定变异_详细结果.csv', 'Encoding', 'UTF-8');

T_adaptive = table((1:num_runs)', results_adaptive(:,1), results_adaptive(:,2), results_adaptive(:,3), ...
    'VariableNames', {'运行次数', 'X坐标', 'Y坐标', '目标值'});
writetable(T_adaptive, 'GA_Results/自适应变异_详细结果.csv', 'Encoding', 'UTF-8');
toc;