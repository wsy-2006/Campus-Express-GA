%% 对比实验：有精英策略 vs 无精英策略
clear; clc;

% 问题数据
points = [5,12,120; 10,25,180; 15,8,100; 18,20,150; 22,5,80;
          25,18,160; 30,10,140; 32,28,110; 38,15,170; 42,25,190];
x_i = points(:,1); y_i = points(:,2); w_i = points(:,3);

% 参数
N = 100; k_tour = 2; eta_c = 2; p_m = 0.1;
sigma_m = [5,3]; max_stagnation = 50; epsilon = 0.001;
num_runs = 20;

% 存储结果
results_with_elite = zeros(num_runs, 1);
results_without_elite = zeros(num_runs, 1);

%% 有精英策略
fprintf('\n1. 有精英策略\n');
for run = 1:num_runs
    rng('shuffle');
    population = [0+50*rand(N,1), 0+30*rand(N,1)];
    fitness = zeros(N,1);
    for i=1:N
        fitness(i) = -sum(w_i.*sqrt((population(i,1)-x_i).^2+(population(i,2)-y_i).^2));
    end
    stagnation = 0; prev_best = -inf;
    for gen = 1:500
        [sorted_fit, idx] = sort(fitness,'descend');
        elites = population(idx(1:10),:);
        n_off = N-10;
        parents = zeros(n_off,2);
        for i=1:n_off
            cand = randi(N,2,1);
            [~,best_c] = max(fitness(cand));
            parents(i,:) = population(cand(best_c),:);
        end
        offspring = zeros(n_off,2);
        shuff = randperm(n_off);
        parents = parents(shuff,:);
        for i=1:2:n_off-1
            p1=parents(i,:); p2=parents(i+1,:);
            for d=1:2
                u=rand();
                if u<=0.5; beta=(2*u)^(1/(eta_c+1));
                else beta=(1/(2*(1-u)))^(1/(eta_c+1)); end
                c1(d)=0.5*((1+beta)*p1(d)+(1-beta)*p2(d));
                c2(d)=0.5*((1-beta)*p1(d)+(1+beta)*p2(d));
            end
            c1(1)=max(0,min(50,c1(1))); c1(2)=max(0,min(30,c1(2)));
            c2(1)=max(0,min(50,c2(1))); c2(2)=max(0,min(30,c2(2)));
            offspring(i,:)=c1; offspring(i+1,:)=c2;
        end
        for i=1:n_off
            if rand()<p_m
                offspring(i,1)=max(0,min(50,offspring(i,1)+sigma_m(1)*randn()));
                offspring(i,2)=max(0,min(30,offspring(i,2)+sigma_m(2)*randn()));
            end
        end
        off_fit = zeros(n_off,1);
        for i=1:n_off
            off_fit(i) = -sum(w_i.*sqrt((offspring(i,1)-x_i).^2+(offspring(i,2)-y_i).^2));
        end
        new_pop = [elites; offspring];
        new_fit = [sorted_fit(1:10); off_fit];
        [new_fit, new_idx] = sort(new_fit,'descend');
        population = new_pop(new_idx(1:N),:);
        fitness = new_fit(1:N);
        if gen>1 && abs(fitness(1)-prev_best)/abs(prev_best)<epsilon
            stagnation = stagnation+1;
            if stagnation>=max_stagnation; break; end
        else; stagnation=0; end
        prev_best = fitness(1);
    end
    results_with_elite(run) = -fitness(1);
    fprintf('第%d次: %.4f\n', run, results_with_elite(run));
end

%% 无精英策略
fprintf('\n2. 无精英策略\n');
for run = 1:num_runs
    rng('shuffle');
    population = [0+50*rand(N,1), 0+30*rand(N,1)];
    fitness = zeros(N,1);
    for i=1:N
        fitness(i) = -sum(w_i.*sqrt((population(i,1)-x_i).^2+(population(i,2)-y_i).^2));
    end
    stagnation = 0; prev_best = -inf;
    for gen = 1:500
        parents = zeros(N,2);
        for i=1:N
            cand = randi(N,2,1);
            [~,best_c] = max(fitness(cand));
            parents(i,:) = population(cand(best_c),:);
        end
        offspring = zeros(N,2);
        shuff = randperm(N);
        parents = parents(shuff,:);
        for i=1:2:N-1
            p1=parents(i,:); p2=parents(i+1,:);
            for d=1:2
                u=rand();
                if u<=0.5; beta=(2*u)^(1/(eta_c+1));
                else beta=(1/(2*(1-u)))^(1/(eta_c+1)); end
                c1(d)=0.5*((1+beta)*p1(d)+(1-beta)*p2(d));
                c2(d)=0.5*((1-beta)*p1(d)+(1+beta)*p2(d));
            end
            c1(1)=max(0,min(50,c1(1))); c1(2)=max(0,min(30,c1(2)));
            c2(1)=max(0,min(50,c2(1))); c2(2)=max(0,min(30,c2(2)));
            offspring(i,:)=c1; offspring(i+1,:)=c2;
        end
        for i=1:N
            if rand()<p_m
                offspring(i,1)=max(0,min(50,offspring(i,1)+sigma_m(1)*randn()));
                offspring(i,2)=max(0,min(30,offspring(i,2)+sigma_m(2)*randn()));
            end
        end
        off_fit = zeros(N,1);
        for i=1:N
            off_fit(i) = -sum(w_i.*sqrt((offspring(i,1)-x_i).^2+(offspring(i,2)-y_i).^2));
        end
        population = offspring;
        fitness = off_fit;
        if gen>1 && abs(fitness(1)-prev_best)/abs(prev_best)<epsilon
            stagnation = stagnation+1;
            if stagnation>=max_stagnation; break; end
        else; stagnation=0; end
        prev_best = fitness(1);
    end
    results_without_elite(run) = -fitness(1);
    fprintf('第%d次: %.4f\n', run, results_without_elite(run));
end


%% 输出对比结果表格
fprintf('\n对比结果汇总\n');
fprintf('指标\t\t有精英策略\t无精英策略\n');
fprintf('最优值\t\t%.4f\t\t%.4f\n', min(results_with_elite), min(results_without_elite));
fprintf('平均值\t\t%.4f\t\t%.4f\n', mean(results_with_elite), mean(results_without_elite));
fprintf('标准差\t\t%.4f\t\t%.4f\n', std(results_with_elite), std(results_without_elite));

%% 保存对比表格
ComparisonTable = table(...
    [min(results_with_elite); mean(results_with_elite); std(results_with_elite)], ...
    [min(results_without_elite); mean(results_without_elite); std(results_without_elite)], ...
    'RowNames', {'最优值', '平均值', '标准差'}, ...
    'VariableNames', {'有精英策略', '无精英策略'});

disp(ComparisonTable);

if ~exist('GA_Results', 'dir')
    mkdir('GA_Results');
end
writetable(ComparisonTable, 'GA_Results/有无精英策略对比结果.csv', 'WriteRowNames', true, 'Encoding', 'UTF-8');
fprintf('\n对比表格已保存到 GA_Results/对比结果表格.csv\n');

%% 绘制简单的柱状图对比
figure;
bar([mean(results_with_elite), mean(results_without_elite)]);
set(gca, 'XTickLabel', {'有精英策略', '无精英策略'});
ylabel('目标函数值（平均值）');
title('精英策略效果对比');
grid on;

% 保存柱状图
saveas(gcf, 'GA_Results/对比柱状图.png');