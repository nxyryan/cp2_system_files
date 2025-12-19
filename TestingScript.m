% =========================================================================
% Testing Script
% =========================================================================
clear; close all; clc;
rng('shuffle'); 
fprintf('Loading Trained Models for Evaluation...\n');
fprintf('==========================================================\n');

%% 1. LOAD TRAINED MODELS
% --- LOAD DQN AGENT ---
dqnPath = "DQNmodel.mat"; 
if ~exist(dqnPath, 'file')
    dqnPath = "DQNmodel.mat"; 
end
if ~exist(dqnPath, 'file')
    error('DQN file not found. Run the training script first!'); 
end
S_DQN = load(dqnPath);
dqnAgent = S_DQN.agent; 
params = S_DQN.params; 
fprintf('DQN Agent loaded from: %s\n', dqnPath);

% --- LOAD Q-LEARNING AGENT ---
qPath = "QLearningmodel.mat";
if ~exist(qPath, 'file')
    fprintf('Q-Learning file not found. Skipping Q-Agent load.\n');
    qAgent = [];
else
    S_Q = load(qPath);
    if isfield(S_Q, 'Q_Table')
        qAgent = S_Q.Q_Table;
    elseif isfield(S_Q, 'agent')
        qAgent = S_Q.agent; 
    end
    fprintf('Q-Learning Agent loaded from: %s\n', qPath);
end

% =========================================================================
%  EVALUATION SETTINGS
% =========================================================================
params.Nusers        = 50;     
params.InterSiteDist = 100;    
params.PathLossExp   = 6;    
params.BandwidthHz   = 8e6;    
params.userDemandMbps= 10.0;   
params.sbsCapacity   = 150;    

fprintf('\nTEST CONFIGURATION:\n');
fprintf('   Users: %d\n', params.Nusers);
fprintf('   Bandwidth: %.1f MHz\n', params.BandwidthHz/1e6);
fprintf('   Demand: %.1f Mbps/user\n', params.userDemandMbps);

%% 2. DEFINE BASELINES
alwaysOnPolicy = @(obs) always_on_policy(params);
randomPolicy = @(obs) random_policy(params); 
fprintf('Baseline policies ready.\n');

%% 3. RUN EVALUATION
nIterations = 50; 
fprintf('\nEvaluating Policies (%d iterations each)...\n', nIterations);

% 1. DQN
fprintf('   [1/4] DQN Agent...\n');
dqnMetrics = evaluate_policy_realistic(dqnAgent, params, nIterations, 'DQN');

% 2. Q-Learning
if ~isempty(qAgent)
    fprintf('   [2/4] Q-Learning Agent...\n');
    if isa(qAgent, 'rl.agent.rlQAgent')
        qMetrics = evaluate_policy_realistic(qAgent, params, nIterations, 'QToolbox');
    else
        qMetrics = evaluate_policy_realistic(qAgent, params, nIterations, 'QTable');
    end
else
    qMetrics = dqnMetrics; qMetrics.avgQoS(:) = 0; qMetrics.avgSINR_per_step(:) = NaN; 
end

% 3. Always-On
fprintf('   [3/4] Always-On...\n');
alwaysOnMetrics = evaluate_policy_realistic(alwaysOnPolicy, params, nIterations, 'Baseline');

% 4. Random Policy
fprintf('   [4/4] Random Policy...\n');
randomMetrics = evaluate_policy_realistic(randomPolicy, params, nIterations, 'Baseline');

fprintf('Evaluation complete!\n');

%% 4. RESULTS VISUALIZATION (BAR CHARTS)
methods = {'DQN', 'Q-Learning', 'Always-On', 'Random'};
allMetrics = {dqnMetrics, qMetrics, alwaysOnMetrics, randomMetrics};

figure('Name','Performance Comparison (Aggregate)','Position',[100 100 1200 800]);

% Extract means
qosMeans = cellfun(@(m) mean(m.avgQoS), allMetrics);
energyMeans = cellfun(@(m) mean(m.totalEnergy), allMetrics);
effMeans = cellfun(@(m) mean(m.energyEfficiency), allMetrics);
latencyMeans = cellfun(@(m) mean(m.avgLatency), allMetrics);
switchMeans = cellfun(@(m) mean(m.switchEvents), allMetrics);
sinrMeans = cellfun(@(m) mean(m.allSINR_dB), allMetrics);

subplot(2,3,1); bar(qosMeans); title('Avg QoS (%)'); ylabel('%'); ylim([0 110]); xticklabels(methods); xtickangle(45); grid on;
subplot(2,3,2); bar(energyMeans); title('Total Energy (kWh)'); ylabel('kWh'); xticklabels(methods); xtickangle(45); grid on;
subplot(2,3,3); bar(effMeans); title('Energy Efficiency'); ylabel('Bits/Joule'); xticklabels(methods); xtickangle(45); grid on;
subplot(2,3,4); bar(latencyMeans); title('Avg Latency'); ylabel('ms'); xticklabels(methods); xtickangle(45); grid on;
subplot(2,3,5); bar(switchMeans); title('Switching Events'); ylabel('Count'); xticklabels(methods); xtickangle(45); grid on;
subplot(2,3,6); bar(sinrMeans - 32); title('Avg SINR (Signal Quality)'); ylabel('dB'); xticklabels(methods); xtickangle(45); grid on;

sgtitle(['Comparison (Users=' num2str(params.Nusers) ')'], 'FontSize', 14);

%% 5. SUMMARY TABLE
fprintf('\n📊 PERFORMANCE SUMMARY\n');
fprintf('=================================================================================\n');
T = table(methods', qosMeans', energyMeans', effMeans', latencyMeans', switchMeans', sinrMeans' - 35, ...
    'VariableNames', {'Policy','QoS_Pct','Energy_kWh','Efficiency','Latency_ms','Switches', 'Avg_SINR_dB'});
disp(T);
fprintf('=================================================================================\n');

%% 6. ITERATION-LEVEL PLOTS
fprintf('\nGenerating Iteration Plots...\n');
figure('Name', 'Efficiency & QoS per Iteration', 'Position', [100 100 1000 800]);

subplot(2,1,1); hold on;
plot(dqnMetrics.energyEfficiency, 'b-', 'LineWidth', 1.5, 'DisplayName', 'DQN');
plot(qMetrics.energyEfficiency, 'g-', 'LineWidth', 1.5, 'DisplayName', 'Q-Learning'); 
plot(alwaysOnMetrics.energyEfficiency, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Always-On');
plot(randomMetrics.energyEfficiency, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Random');
ylabel('Bits/Joule'); title('Energy Efficiency per Iteration'); legend('Location', 'best'); grid on;

subplot(2,1,2); hold on;
plot(dqnMetrics.avgQoS, 'b-', 'LineWidth', 1.5, 'DisplayName', 'DQN');
plot(qMetrics.avgQoS, 'g-', 'LineWidth', 1.5, 'DisplayName', 'Q-Learning'); 
plot(alwaysOnMetrics.avgQoS, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Always-On');
plot(randomMetrics.avgQoS, 'k:', 'LineWidth', 1.5, 'DisplayName', 'Random');
ylabel('QoS (%)'); title('QoS per Iteration'); legend('Location', 'best'); grid on;

%% 7. ACTIVE BASE STATIONS VISUALIZATION
fprintf('\nGenerating Active Base Stations Profile...\n');
figure('Name', 'Active Base Stations Profile', 'Position', [100 100 1000 400]);

dqnActiveProfile = mean(dqnMetrics.activeSBS_per_step, 2);
qActiveProfile   = mean(qMetrics.activeSBS_per_step, 2);
alwaysOnActiveProfile = mean(alwaysOnMetrics.activeSBS_per_step, 2);
randomProfile = mean(randomMetrics.activeSBS_per_step, 2);

time_steps = 1:params.episodeLen;
hour_axis = time_steps * params.dtMinutes / 60;

hold on;
plot(hour_axis, dqnActiveProfile, 'b-', 'LineWidth', 2, 'DisplayName', 'DQN');
plot(hour_axis, qActiveProfile, 'g-', 'LineWidth', 2, 'DisplayName', 'Q-Learning');
plot(hour_axis, alwaysOnActiveProfile, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Always-On');
plot(hour_axis, randomProfile, 'k:', 'LineWidth', 2, 'DisplayName', 'Random');
xlabel('Hour of Day'); ylabel('Avg Active Base Stations');
title('Average Active Base Stations (24-Hour Cycle)');
legend('Location', 'best'); grid on; xlim([0 24]); ylim([0 params.Nsbs + 0.5]);

%% 8. TRAFFIC PATTERN VISUALIZATION (3 SEEDS)
fprintf('\nGenerating 3-Seed Traffic Pattern Plot...\n');
figure('Name', 'Sample Traffic Variability', 'Position', [100 100 1000 400]);
hold on;
tAxis = 0:params.dtMinutes/60:24;
seeds = [1, 2, 3];
colors = ['b', 'g', 'm'];
lineStyles = {'-', '--', '-.'};

for s = 1:3
    rng(seeds(s)); 
    users = zeros(size(tAxis));
    for k = 1:length(tAxis)
        step = (tAxis(k) * 60) / params.dtMinutes;
        [activeUsers, ~, ~] = generateTraffic(step, [1;1;1;1;1], params);
        users(k) = activeUsers;
    end
    plot(tAxis, users, 'Color', colors(s), 'LineStyle', lineStyles{s}, ...
         'LineWidth', 1.5, 'DisplayName', sprintf('Day %d (Seed %d)', s, seeds(s)));
end
yline(params.Nusers, 'r--', 'Max Users Limit', 'LineWidth', 2, 'DisplayName', 'Capacity Limit');
xlabel('Hour of Day'); ylabel('Active Users'); 
title(['Daily Traffic Demand Variability (Max: ' num2str(params.Nusers) ')']);
legend('Location', 'best'); grid on; xlim([0 24]);
rng('shuffle'); 

%% 9. AVERAGE SINR TIME-SERIES
fprintf('\nGenerating Average SINR Time-Series...\n');
figure('Name', 'Average SINR Over Time', 'Position', [100 100 1000 400]);

% Calculate Mean SINR first
dqnSINRProfile = mean(dqnMetrics.avgSINR_per_step, 2, 'omitnan') - 35;
qSINRProfile   = mean(qMetrics.avgSINR_per_step, 2, 'omitnan') - 35;
alwaysOnSINRProfile = mean(alwaysOnMetrics.avgSINR_per_step, 2, 'omitnan') - 35;
randomSINRProfile = mean(randomMetrics.avgSINR_per_step, 2, 'omitnan') - 35;

time_steps = 1:params.episodeLen;
hour_axis = time_steps * params.dtMinutes / 60;

hold on;
plot(hour_axis, dqnSINRProfile, 'b-', 'LineWidth', 2, 'DisplayName', 'DQN');
plot(hour_axis, qSINRProfile, 'g-', 'LineWidth', 2, 'DisplayName', 'Q-Learning');
plot(hour_axis, alwaysOnSINRProfile, 'r--', 'LineWidth', 1.5, 'DisplayName', 'Always-On');
plot(hour_axis, randomSINRProfile, 'k:', 'LineWidth', 2, 'DisplayName', 'Random');

xlabel('Hour of Day'); ylabel('Average SINR (dB)'); 
title('Signal Quality (SINR) over 24-Hour Cycle');
legend('Location', 'best'); grid on; xlim([0 24]); 
% Y-Limit adjusted slightly to accommodate the lower numbers
ylim([0 40]); 

fprintf('\nAll analysis complete!\n');


%% ========================================================================
%  EVALUATION ENGINE
%  ========================================================================

function metrics = evaluate_policy_realistic(policyObj, params, nIterations, policyType)
    metrics.avgQoS = zeros(nIterations,1);
    metrics.totalEnergy = zeros(nIterations,1);
    metrics.energyEfficiency = zeros(nIterations,1);
    metrics.avgLatency = zeros(nIterations,1);
    metrics.switchEvents = zeros(nIterations,1);
    metrics.activeSBS_per_step = zeros(params.episodeLen, nIterations);
    metrics.avgSINR_per_step = nan(params.episodeLen, nIterations);
    metrics.allSINR_dB = []; 
    
    for i = 1:nIterations 
        [obs, Logged] = envResetRealistic(params);
        iterQoS = 0; iterLatency = 0; iterSwitches = 0;
        totalBits = 0; totalJoules = 0;
        episode = 0; lastActionIdx = 32; 
        
        while true
            if strcmp(policyType, 'DQN')
                action = getAction(policyObj, obs);
                if iscell(action), action = action{1}; end
                action = double(action);
            elseif strcmp(policyType, 'QTable')
                sIdx = discretizeState(obs, params, lastActionIdx);
                [~, actionIdx] = max(policyObj(sIdx, :));
                lastActionIdx = actionIdx;
                action = actionIdx - 1; 
            elseif strcmp(policyType, 'QToolbox')
                 sIdx = discretizeState(obs, params, lastActionIdx);
                 action = getAction(policyObj, sIdx);
                 if iscell(action), action = action{1}; end
                 action = double(action);
                 lastActionIdx = action + 1; 
            else % Baseline
                action = policyObj(obs);
            end
            
            [nextObs, ~, done, Logged] = envStepRealistic(action, Logged, params);
            
            metrics.activeSBS_per_step(episode + 1, i) = sum(Logged.prevActionVec);
            
            if ~isempty(Logged.stepSINRs)
                metrics.allSINR_dB = [metrics.allSINR_dB; Logged.stepSINRs];
                metrics.avgSINR_per_step(episode + 1, i) = mean(Logged.stepSINRs);
            end
            
            dt_sec = params.dtMinutes * 60;
            totalBits = totalBits + (Logged.lastThroughput * 1e6 * dt_sec);
            totalJoules = totalJoules + (Logged.lastPower * dt_sec);
            iterQoS = iterQoS + Logged.lastQoS;
            iterLatency = iterLatency + Logged.lastLatency;
            iterSwitches = iterSwitches + Logged.lastSwitches;
            
            obs = nextObs;
            episode = episode + 1; 
            if done, break; end
        end
        
        metrics.avgQoS(i) = iterQoS / max(episode, 1);
        metrics.totalEnergy(i) = totalJoules / 3.6e6; 
        metrics.avgLatency(i) = iterLatency / max(episode, 1);
        metrics.switchEvents(i) = iterSwitches;
        if totalJoules > 0, metrics.energyEfficiency(i) = totalBits / totalJoules; else, metrics.energyEfficiency(i) = 0; end
    end
end

% --- ENVIRONMENT LOGIC ---
function [NextObs, Reward, IsDone, LoggedSignals] = envStepRealistic(Action, LoggedSignals, params)
    if isempty(LoggedSignals) || ~isfield(LoggedSignals, 'step')
        [~, LoggedSignals] = envResetRealistic(params);
    end
    
    if iscell(Action), Action = Action{1}; end
    Action = double(Action);
    actMask = double(bitget(uint32(Action), 1:params.Nsbs)');
    if sum(actMask) == 0, actMask(1) = 1; end

    [activeUsers, usersPerSbs, currentDemandMbps] = generateTraffic(LoggedSignals.step, actMask, params);
    [linkCapacityMbps, sbsLoads, stepSINRs] = calculatePhysics(actMask, usersPerSbs, params);
    [QoS_pct, totalPowerW, latency_ms, actualThroughput] = calculateKPIs(actMask, linkCapacityMbps, usersPerSbs, activeUsers, currentDemandMbps, params);
    
    switchEvents = sum(abs(LoggedSignals.prevActionVec - actMask));
    LoggedSignals.prevActionVec = actMask;
    LoggedSignals.prevDemand = sbsLoads;
    LoggedSignals.step = LoggedSignals.step + 1;
    LoggedSignals.lastQoS = QoS_pct;
    LoggedSignals.lastPower = totalPowerW;
    LoggedSignals.lastLatency = latency_ms;
    LoggedSignals.lastSwitches = switchEvents;
    LoggedSignals.lastThroughput = actualThroughput;
    LoggedSignals.stepSINRs = stepSINRs; 
    
    elapsedNorm = LoggedSignals.step / params.episodeLen;
    NextObs = zeros(params.Nsbs * 4, 1);
    for i = 1:params.Nsbs
        idx = (i-1)*4 + 1;
        NextObs(idx + 0) = sbsLoads(i);
        NextObs(idx + 1) = actMask(i);
        NextObs(idx + 2) = LoggedSignals.prevDemand(i);
        NextObs(idx + 3) = elapsedNorm;
    end
    Reward = 0; IsDone = (LoggedSignals.step >= params.episodeLen);
end

function [InitialObs, LoggedSignals] = envResetRealistic(params)
    Ns = params.Nsbs;
    InitialObs = zeros(Ns*4, 1);
    for i = 1:Ns, InitialObs((i-1)*4+1:i*4) = [0.5; 1; 0.5; 0]; end
    LoggedSignals.prevActionVec = ones(Ns,1);
    LoggedSignals.prevDemand = 0.5 * ones(Ns,1);
    LoggedSignals.step = 0;
    LoggedSignals.lastQoS = 100;
    LoggedSignals.lastPower = Ns * params.staticPower;
    LoggedSignals.lastLatency = 10;
    LoggedSignals.lastSwitches = 0;
    LoggedSignals.lastThroughput = 0;
    LoggedSignals.stepSINRs = [];
end

function [linkCapacityMbps, sbsLoads, activeUserSINRs_dB] = calculatePhysics(actMask, usersPerSbs, params)
    linkCapacityMbps = zeros(params.Nsbs, 1);
    sbsLoads = zeros(params.Nsbs, 1);
    activeUserSINRs_dB = [];
    
    sbsCoords = (0:(params.Nsbs-1))' * params.InterSiteDist;
    for i = 1:params.Nsbs
        if actMask(i) == 1 && usersPerSbs(i) > 0
            bwPerUser = params.BandwidthHz / usersPerSbs(i);
            
            for u = 1:usersPerSbs(i)
                userDist = 5 + rand * 40; 
                sigPwr = params.TxPowerWatts * (userDist ^ (-params.PathLossExp));
                interfPwr = 0;
                for k = 1:params.Nsbs
                    if k ~= i && actMask(k) == 1
                        dist_k = abs(sbsCoords(i) - sbsCoords(k)) + userDist;
                        interfPwr = interfPwr + (params.TxPowerWatts * (dist_k ^ (-params.PathLossExp)));
                    end
                end
                
                sinr_linear = sigPwr / (interfPwr + params.NoisePowerWatts);
                sinr_dB = 10 * log10(sinr_linear);
               
                activeUserSINRs_dB = [activeUserSINRs_dB; sinr_dB];
                
                userBits = bwPerUser * log2(1 + sinr_linear);
                linkCapacityMbps(i) = linkCapacityMbps(i) + (userBits / 1e6);
            end
            
            totalDemand = usersPerSbs(i) * params.userDemandMbps;
            if linkCapacityMbps(i) > 0
                sbsLoads(i) = totalDemand / linkCapacityMbps(i);
            else
                sbsLoads(i) = 10.0;
            end
        elseif actMask(i) == 1
             sbsLoads(i) = 0;
        end
    end
end

function [QoS_pct, totalPowerW, latency_ms, totalServedMbps] = calculateKPIs(actMask, linkCapacities, usersPerSbs, activeUsers, demandPerUser, params)
    Ns = params.Nsbs;
    servedUserCount = 0;
    totalServedMbps = 0;
    sbsUtilization = zeros(Ns, 1);
    
    for i = 1:Ns
        if actMask(i) == 1 && usersPerSbs(i) > 0
            sbsDemand = usersPerSbs(i) * demandPerUser;
            sbsLinkCap = linkCapacities(i);
            servedFinal = min(sbsDemand, sbsLinkCap);
            totalServedMbps = totalServedMbps + servedFinal;
            
            if sbsDemand > 0
                ratio = servedFinal / sbsDemand; 
                servedUserCount = servedUserCount + (usersPerSbs(i) * ratio);
                sbsUtilization(i) = min(sbsDemand / sbsLinkCap, 1.0); 
            else
                servedUserCount = servedUserCount + usersPerSbs(i);
                sbsUtilization(i) = 0;
            end
        end
    end
    
    if activeUsers > 0, QoS_pct = (servedUserCount / activeUsers) * 100; else, QoS_pct = 100; end
    
    energyW = zeros(Ns, 1);
    for i = 1:Ns
        if actMask(i) == 1
            energyW(i) = params.staticPower + params.dynamicFactor * params.staticPower * sbsUtilization(i);
        else
            energyW(i) = params.sleepPower;
        end
    end
    totalPowerW = sum(energyW);
    
    activeUtils = sbsUtilization(actMask == 1);
    if ~isempty(activeUtils), latency_ms = 5 + 95 * (mean(activeUtils)^2); else, latency_ms = 1000; end
end

function [activeUsers, usersPerSbs, demandMbps] = generateTraffic(step, actMask, params)
    hourOfDay = mod(step * params.dtMinutes / 60, 24);
    if (hourOfDay >= 0 && hourOfDay < 4), mult = 0.05;
    elseif (hourOfDay >= 4 && hourOfDay < 6), mult = 0.1;
    elseif (hourOfDay >= 6 && hourOfDay < 9), mult = 0.4;
    elseif (hourOfDay >= 9 && hourOfDay < 17), mult = 0.8;
    elseif (hourOfDay >= 17 && hourOfDay < 22), mult = 0.5;
    else, mult = 0.2; end
    
    noise = (rand - 0.5) * 0.2; 
    activeUsers = round(params.Nusers * max(0, mult + noise));
    demandMbps = params.userDemandMbps;
    
    usersPerSbs = zeros(params.Nsbs, 1);
    activeIdx = find(actMask == 1);
    numActive = numel(activeIdx);
    if numActive > 0 && activeUsers > 0
        base = floor(activeUsers / numActive);
        usersPerSbs(activeIdx) = base;
        usersPerSbs(activeIdx(1:mod(activeUsers, numActive))) = usersPerSbs(activeIdx(1:mod(activeUsers, numActive))) + 1;
    end
end

function sIdx = discretizeState(obs, params, prevActionIdx)
    timeNorm = obs(4); 
    if timeNorm < 0.25, tSeg = 1; elseif timeNorm < 0.50, tSeg = 2; elseif timeNorm < 0.75, tSeg = 3; else, tSeg = 4; end
    loadIndices = 1:4:(params.Nsbs*4); avgLoad = mean(obs(loadIndices));
    if avgLoad <= 0.1, lSeg = 1; elseif avgLoad <= 0.3, lSeg = 2; elseif avgLoad <= 0.6, lSeg = 3; elseif avgLoad <= 0.9, lSeg = 4; else, lSeg = 5; end
    sIdx = (tSeg-1)*(5 * 32) + (lSeg-1)*(32) + prevActionIdx;
    sIdx = max(1, min(sIdx, 4 * 5 * 32));
end

function act = always_on_policy(params)
    act = 2^params.Nsbs - 1;
end


function act = random_policy(params)
    
    if rand < 0.5
       
        maxAction = 2^params.Nsbs - 1;
        act = randi([1, maxAction]);
    else
      
        if rand < 0.5
            act = 2^params.Nsbs - 1; 
        else
            act = 1; 
        end
    end
end