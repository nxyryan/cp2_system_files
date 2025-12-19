% =========================================================================
%  Q-LEARNING TRAINING SCRIPT
% =========================================================================
clear; close all; clc; rng(0);
fprintf('STARTING: Tabular Q-Learning Training\n');

%% CONFIGURATION & PARAMETERS 
% -------------------------------------------------------------------------
params.Nsbs         = 5;           
params.Nusers       = 50;          
params.episodeLen   = 96;          
params.dtMinutes    = 15;          

% Energy & Physics
params.staticPower  = 150;
params.dynamicFactor= 0.8;         
params.sleepPower   = 5;
params.switchCost   = 20;          

params.userDemandMbps  = 10.0;     
params.BandwidthHz     = 8e6;    
params.TxPowerWatts    = 1.0;      
params.NoisePowerWatts = 1e-13;    
params.PathLossExp     = 6;      
params.InterSiteDist   = 200;     
params.sbsCapacity     = 150;     

% Reward Weights
params.alpha = 5.0;   % QoS
params.beta  = 4.0;   % Energy
params.gamma = 0.2;   % Latency
params.delta = 0.1;   % Switching

% Q-Learning Specific Hyperparameters
qCfg.MaxEpisodes      = 5000;  
qCfg.Alpha            = 0.01;  % Learning Rate
qCfg.Gamma            = 0.99;  % Discount Factor
qCfg.EpsilonStart     = 1.0;   
qCfg.EpsilonEnd       = 0.01;  
qCfg.PlateauEpisode   = 1500;  
saveModelPath = "QLearningmodel.mat";

%% INITIALIZE Q-TABLE
% -------------------------------------------------------------------------
NumTimeSegs = 4;
NumTrafficLvls = 5;
NumConfigs = 2^params.Nsbs;
NumStates = NumTimeSegs * NumTrafficLvls * NumConfigs; % 
NumActions = 2^params.Nsbs;

Q_Table = zeros(NumStates, NumActions);
fprintf('Q-Table Initialized: [%d x %d] matrix\n', NumStates, NumActions);

%% TRAINING LOOP
% -------------------------------------------------------------------------
epsilon = qCfg.EpsilonStart;
epsilonDecay = (qCfg.EpsilonStart - qCfg.EpsilonEnd) / qCfg.PlateauEpisode;
rewardHistory = zeros(qCfg.MaxEpisodes, 1);

fprintf('\nStarting Training Loop...\n');
tic;

for episode = 1:qCfg.MaxEpisodes
    % Reset Environment
    [obs, LoggedSignals] = envResetRealistic(params);
    % Initial config is 32 (All ON) to match envReset
    stateIdx = discretizeState(obs, params, 32); 
    
    totalReward = 0;
    
    for step = 1:params.episodeLen
        % --- 1. Epsilon-Greedy Action Selection ---
        if rand < epsilon
            actionIdx = randi(NumActions); % Explore
        else
            [~, actionIdx] = max(Q_Table(stateIdx, :)); % Exploit
        end
        
        % --- 2. Execute Action in Environment ---
        % Pass integer index (1..32)
        [nextObs, reward, done, LoggedSignals] = envStepRealistic(actionIdx, LoggedSignals, params);
        
        % --- 3. Discretize Next State ---
        nextStateIdx = discretizeState(nextObs, params, actionIdx);
        
        % --- 4. Q-Learning Update Rule (Bellman) ---
        maxQ_next = max(Q_Table(nextStateIdx, :));
        current_Q = Q_Table(stateIdx, actionIdx);
        
        new_Q = current_Q + qCfg.Alpha * (reward + qCfg.Gamma * maxQ_next - current_Q);
        Q_Table(stateIdx, actionIdx) = new_Q;
        
        % --- 5. Advance ---
        stateIdx = nextStateIdx;
        obs = nextObs;
        totalReward = totalReward + reward;
        
        if done, break; end
    end
    
    rewardHistory(episode) = totalReward;
    
    % Decay Epsilon
    if episode < qCfg.PlateauEpisode
        epsilon = max(qCfg.EpsilonEnd, epsilon - epsilonDecay);
    else
        epsilon = qCfg.EpsilonEnd;
    end
    
    % Progress Logging
    if mod(episode, 250) == 0
        avgR = mean(rewardHistory(max(1, episode-99):episode));
        fprintf('Ep: %4d | Avg Reward: %8.2f | Epsilon: %.3f\n', episode, avgR, epsilon);
    end
end
trainingTime = toc;
fprintf('\nTraining Finished in %.2f min.\n', trainingTime/60);

% --- PLOTTING REWARD HISTORY ---
fprintf('Generating Plots...\n');
figure('Name', 'Q-Learning Training Progress', 'Color', 'w');
plot(rewardHistory, 'Color', [0.8 0.8 0.8], 'DisplayName', 'Raw Reward'); hold on;
% Calculate Moving Average (Window = 50)
window = 50;
movingAvg = movmean(rewardHistory, window);
plot(movingAvg, 'LineWidth', 2, 'Color', 'b', 'DisplayName', 'Average Reward');
xlabel('Episode');
ylabel('Total Reward');
title(['Q-Learning Training Progress (Avg Reward per ' num2str(window) ' Episodes)']);
legend('Location', 'best');
grid on;
drawnow;

save(saveModelPath, 'Q_Table', 'rewardHistory', 'params');

%% 4. EVALUATION
% -------------------------------------------------------------------------
fprintf('\nEvaluating Q-Table Policy (50 Episodes)...\n');
runEvaluation(Q_Table, params);


function sIdx = discretizeState(obs, params, prevActionIdx)
    timeNorm = obs(4); 
    if timeNorm < 0.25, tSeg = 1;
    elseif timeNorm < 0.50, tSeg = 2;
    elseif timeNorm < 0.75, tSeg = 3;
    else, tSeg = 4;
    end
    
    loadIndices = 1:4:(params.Nsbs*4);
    avgLoad = mean(obs(loadIndices));
    
    if avgLoad <= 0.1, lSeg = 1;      
    elseif avgLoad <= 0.3, lSeg = 2; 
    elseif avgLoad <= 0.6, lSeg = 3; 
    elseif avgLoad <= 1.0, lSeg = 4;  
    else, lSeg = 5;                  
    end
    
    % 3. Calculate Unique Linear Index
    NumTraffic = 5;
    NumActions = 2^params.Nsbs;
    
    sIdx = (tSeg-1)*(NumTraffic * NumActions) + ...
           (lSeg-1)*(NumActions) + ...
           prevActionIdx;
    sIdx = max(1, min(sIdx, 4 * 5 * NumActions));
end

%% ========================================================================
%  ENVIRONMENT LOGIC 
%  ========================================================================
function [NextObs, Reward, IsDone, LoggedSignals] = envStepRealistic(ActionIdx, LoggedSignals, params)
    ActionInt = ActionIdx - 1; % Convert 1..32 to 0..31
    if isempty(LoggedSignals) || ~isfield(LoggedSignals, 'step')
        [~, LoggedSignals] = envResetRealistic(params);
    end
    
    % Decode Action
    actMask = double(bitget(uint32(ActionInt), 1:params.Nsbs)');
    if sum(actMask) == 0, actMask(1) = 1; end 
    
    % 1. Traffic
    [activeUsers, usersPerSbs] = generateTraffic(LoggedSignals.step, actMask, params);
    
    % 2. Physics 
    [totalSysTput, loads] = calculatePhysics(actMask, usersPerSbs, params);
    
    % 3. KPIs
    [QoS_pct, totalPowerW, latency_ms] = calculateKPIs(actMask, loads, usersPerSbs, activeUsers, params);
    
    % 4. Reward
    switchEvents = sum(abs(LoggedSignals.prevActionVec - actMask));
    score_QoS       = params.alpha * (QoS_pct / 100);
    penalty_Power   = params.beta  * (totalPowerW / 1000);
    penalty_Latency = params.gamma * (latency_ms / 1000);
    penalty_Switch  = params.delta * switchEvents;
    
    Reward = score_QoS - penalty_Power - penalty_Latency - penalty_Switch;
    
    % 5. State Update
    LoggedSignals = updateLogs(LoggedSignals, actMask, loads, QoS_pct, totalPowerW, totalSysTput);
    
    elapsedNorm = LoggedSignals.step / params.episodeLen;
    NextObs = zeros(params.Nsbs * 4, 1);
    for i = 1:params.Nsbs
        idx = (i-1)*4 + 1;
        NextObs(idx + 0) = loads(i);
        NextObs(idx + 1) = actMask(i);
        NextObs(idx + 2) = LoggedSignals.prevDemand(i);
        NextObs(idx + 3) = elapsedNorm;
    end
    IsDone = (LoggedSignals.step >= params.episodeLen);
end

function [InitialObs, LoggedSignals] = envResetRealistic(params)
    Ns = params.Nsbs;
    InitialObs = zeros(Ns*4, 1);
    for i = 1:Ns
        idx = (i-1)*4 + 1;
        InitialObs(idx + 0) = 0.5; InitialObs(idx + 1) = 1;
        InitialObs(idx + 2) = 0.5; InitialObs(idx + 3) = 0;
    end
    LoggedSignals.prevActionVec = ones(Ns,1);
    LoggedSignals.prevDemand    = 0.5 * ones(Ns,1);
    LoggedSignals.step          = 0;
    LoggedSignals.lastQoS       = 100;
    LoggedSignals.lastPower     = Ns * params.staticPower;
    LoggedSignals.lastLatency   = 10;
    LoggedSignals.lastThroughput= 0;
end

%% ========================================================================
%  HELPER FUNCTIONS 
%  ========================================================================
function [activeUsers, usersPerSbs] = generateTraffic(step, actMask, params)
    hourOfDay = mod(step * params.dtMinutes / 60, 24);
    if (hourOfDay >= 0 && hourOfDay < 4), mult = 0.05;
    elseif (hourOfDay >= 4 && hourOfDay < 6), mult = 0.1;
    elseif (hourOfDay >= 6 && hourOfDay < 9), mult = 0.4;
    elseif (hourOfDay >= 9 && hourOfDay < 17), mult = 0.8;
    elseif (hourOfDay >= 17 && hourOfDay < 22), mult = 0.5;
    else, mult = 0.2; end
    noise = (rand - 0.5) * 0.2; 
    trafficMultiplier = max(0, mult + noise);
    activeUsers = round(params.Nusers * trafficMultiplier);
    activeUsers = max(0, activeUsers); 
    
    usersPerSbs = zeros(params.Nsbs, 1);
    activeIdx = find(actMask == 1);
    numActive = numel(activeIdx);
    if numActive > 0 && activeUsers > 0
        base = floor(activeUsers / numActive);
        usersPerSbs(activeIdx) = base;
        remainder = mod(activeUsers, numActive);
        usersPerSbs(activeIdx(1:remainder)) = usersPerSbs(activeIdx(1:remainder)) + 1;
    end
end

function [totalSystemThroughput, loads] = calculatePhysics(actMask, usersPerSbs, params)
    % --- SHARED BANDWIDTH + SUPPLY/DEMAND LOAD ---
    Ns = params.Nsbs;
    sbsCoords = (0:(Ns-1))' * params.InterSiteDist;
    loads = zeros(Ns, 1);
    totalSystemThroughput = 0;

    for i = 1:Ns
        sbsCapacityMbps = 0;
        
        if actMask(i) == 1 && usersPerSbs(i) > 0
            % Share the Bandwidth 
            bwPerUser = params.BandwidthHz / usersPerSbs(i);
            
            for u = 1:usersPerSbs(i)
                userDist = 5 + rand * 40; 
                h_signal = userDist ^ (-params.PathLossExp);
                sigPwr = params.TxPowerWatts * h_signal;
                interfPwr = 0;
                for k = 1:Ns
                    if k ~= i && actMask(k) == 1
                        dist_to_k = abs(sbsCoords(i) - sbsCoords(k)) + userDist;
                        h_interf = dist_to_k ^ (-params.PathLossExp);
                        interfPwr = interfPwr + (params.TxPowerWatts * h_interf);
                    end
                end
                sinr = sigPwr / (interfPwr + params.NoisePowerWatts);
                
                %Use Shared BW for Capacity
                userBits = bwPerUser * log2(1 + sinr);
                sbsCapacityMbps = sbsCapacityMbps + (userBits / 1e6);
            end
            
            totalSystemThroughput = totalSystemThroughput + sbsCapacityMbps;
            
            % Load = Total Demand / Total Capacity
            totalDemand = usersPerSbs(i) * params.userDemandMbps;
            if sbsCapacityMbps > 0
                loads(i) = totalDemand / sbsCapacityMbps;
            else
                loads(i) = 10.0; 
            end
        elseif actMask(i) == 1
             loads(i) = 0;
        end
    end
end

function [QoS_pct, totalPowerW, latency_ms] = calculateKPIs(actMask, loads, usersPerSbs, activeUsers, params)
    energyW = zeros(params.Nsbs, 1);
    for i = 1:params.Nsbs
        if actMask(i) == 1
            dynamic = params.dynamicFactor * params.staticPower * min(loads(i), 1.0);
            energyW(i) = params.staticPower + dynamic;
        else
            energyW(i) = params.sleepPower;
        end
    end
    totalPowerW = sum(energyW);
    
    servedUsers = 0;
    for i = 1:params.Nsbs
        if usersPerSbs(i) > 0
            if loads(i) <= 1.0
                servedUsers = servedUsers + usersPerSbs(i);
            else
                ratio = 1.0 / loads(i);
                servedUsers = servedUsers + (usersPerSbs(i) * ratio);
            end
        end
    end
    if activeUsers > 0, QoS_pct = 100 * (servedUsers / activeUsers); else, QoS_pct = 100; end
    
    activeLoads = loads(actMask == 1);
    if ~isempty(activeLoads)
        avgLoad = mean(activeLoads);
        latency_ms = 5 + 95 * (avgLoad^2); 
    else latency_ms = 1000; end
end

function LoggedSignals = updateLogs(LoggedSignals, actMask, loads, QoS, Pwr, Tput)
    LoggedSignals.prevActionVec = actMask;
    LoggedSignals.prevDemand    = loads;
    LoggedSignals.step          = LoggedSignals.step + 1;
    LoggedSignals.lastQoS       = QoS;
    LoggedSignals.lastPower     = Pwr;
    LoggedSignals.lastThroughput= Tput;
end

function runEvaluation(Q_Table, params)
    evalEpisodes = 10;
    sumQoS = 0; sumEE = 0;
    
    for i = 1:evalEpisodes
        [obs, Logged] = envResetRealistic(params);
        
        lastAction = 32;
        
        epBits = 0; epJoules = 0;
        while true
            sIdx = discretizeState(obs, params, lastAction);
            [~, actionIdx] = max(Q_Table(sIdx, :));
            
            [obs, ~, done, Logged] = envStepRealistic(actionIdx, Logged, params);
            lastAction = actionIdx;
            
            dt = params.dtMinutes*60;
            epBits = epBits + (Logged.lastThroughput*1e6*dt);
            epJoules = epJoules + (Logged.lastPower*dt);
            sumQoS = sumQoS + Logged.lastQoS;
            
            if done, break; end
        end
        sumEE = sumEE + (epBits/max(1,epJoules));
    end
    fprintf('Avg QoS: %.2f%% | Avg EE: %.2f Bits/Joule\n', sumQoS/(evalEpisodes*params.episodeLen), sumEE/evalEpisodes);
end