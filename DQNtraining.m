% =========================================================================
%  DQN TRAINING SCRIPT
% =========================================================================
clear; close all; clc; rng(0);
fprintf('STARTING: DQN Training\n');

%% 1. CONFIGURATION & PARAMETERS
% -------------------------------------------------------------------------
% Network & Simulation Settings
params.Nsbs         = 5;           % Number of Small Base Stations
params.Nusers       = 50;          % Max users
params.episodeLen   = 96;          % Steps per episode (24h)
params.dtMinutes    = 15;          % Time step duration

% Energy Consumption Model (Watts)
params.staticPower  = 150;
params.dynamicFactor= 0.8;         
params.sleepPower   = 25;
params.switchCost   = 20;          

% Traffic & Physics
params.baseUserRate    = 1;        
params.peakUserRate    = 10;        
params.userDemandMbps  = 10.0;    
params.BandwidthHz     = 8e6;
params.TxPowerWatts    = 1.0;       
params.NoisePowerWatts = 1e-13;    
params.PathLossExp     = 6;      
params.InterSiteDist   = 200;      
params.sbsCapacity     = 150;      

% Reward Weights
params.alpha = 5.0;   % QoS Weight 
params.beta  = 4.0;   % Energy Weight 
params.gamma = 0.2;   % Latency Weight 
params.delta = 0.1;   % Switching Cost Weight

% DQN Agent Configuration
dqnCfg.MaxEpisodes        = 5000;
dqnCfg.MaxStepsPerEpisode = params.episodeLen;
dqnCfg.LearnRate          = 0.001;
dqnCfg.Discount           = 0.995;
dqnCfg.MiniBatchSize      = 256;
dqnCfg.PlateauEpisode     = 1500;  

saveAgentPath = "DQNmodel.mat";
doTrain       = true;


global TRAIN_LOG;
TRAIN_LOG.EpCount = 0;
TRAIN_LOG.Power   = [];
TRAIN_LOG.Switch  = [];
TRAIN_LOG.Reward  = [];

%% 2. ENVIRONMENT INITIALIZATION
% -------------------------------------------------------------------------
obsLen = params.Nsbs * 4; 
obsInfo = rlNumericSpec([obsLen 1], "LowerLimit", -inf, "UpperLimit", inf);
obsInfo.Name = "sbsObservations";

nActions = 2^params.Nsbs;
actInfo = rlFiniteSetSpec(0:(nActions-1));
actInfo.Name = "sbsActions";

% We pass 'params' to the environment functions
env = rlFunctionEnv(obsInfo, actInfo, ...
    @(Action,LoggedSignals) envStepRealistic(Action,LoggedSignals,params), ...
    @() envResetRealistic(params));

fprintf("Environment Ready: %d States, %d Actions\n", obsLen, nActions);

%% 3. NETWORK ARCHITECTURE & AGENT OPTIONS
% -------------------------------------------------------------------------
layers = [
    featureInputLayer(obsLen, "Normalization", "none", "Name", "state")
    fullyConnectedLayer(256, "Name", "fc1")
    reluLayer("Name", "relu1")
    fullyConnectedLayer(128, "Name", "fc2")
    reluLayer("Name", "relu2")
    fullyConnectedLayer(64,  "Name", "fc3")
    reluLayer("Name", "relu3")
    fullyConnectedLayer(nActions, "Name", "fcOut")
];

qNet = dlnetwork(layerGraph(layers));
critic = rlVectorQValueFunction(qNet, obsInfo, actInfo);

decaySteps = dqnCfg.PlateauEpisode * dqnCfg.MaxStepsPerEpisode;

agentOpts = rlDQNAgentOptions( ...
    'DiscountFactor', dqnCfg.Discount, ...
    'MiniBatchSize', dqnCfg.MiniBatchSize, ...
    'ExperienceBufferLength', 1e6, ...
    'TargetUpdateFrequency', 50, ...
    'UseDoubleDQN', true);

agentOpts.EpsilonGreedyExploration.Epsilon      = 1.0;
agentOpts.EpsilonGreedyExploration.EpsilonMin   = 0.01;
agentOpts.EpsilonGreedyExploration.EpsilonDecay = (1.0 - 0.01) / decaySteps;

agentOpts.CriticOptimizerOptions = rlOptimizerOptions( ...
    'LearnRate', dqnCfg.LearnRate, ...
    'GradientThreshold', 1, ...
    'L2RegularizationFactor', 1e-4);

agent = rlDQNAgent(critic, agentOpts);
fprintf("Agent Initialized.\n");

%% 4. TRAINING LOOP
% -------------------------------------------------------------------------
if doTrain
    trainOpts = rlTrainingOptions( ...
        'MaxEpisodes', dqnCfg.MaxEpisodes, ...
        'MaxStepsPerEpisode', dqnCfg.MaxStepsPerEpisode, ...
        'Plots', "training-progress", ...
        'Verbose', false, ... % Reduced verbosity to speed up printing
        'ScoreAveragingWindowLength', 50);
    
    fprintf('\nStarting Training...\n');
    
    % Clear Log before start
    TRAIN_LOG.EpCount = 0;
    TRAIN_LOG.Power = zeros(dqnCfg.MaxEpisodes, 1);
    TRAIN_LOG.Switch = zeros(dqnCfg.MaxEpisodes, 1);
    
    trainingStats = train(agent, env, trainOpts);
    
    fprintf('\nTraining Finished.\n');
    
% --- GENERATE PLOTS FROM GLOBAL ---
    fprintf('Generating Individual Plots...\n');
    
    % Extract valid data
    validEps = 1:TRAIN_LOG.EpCount;
    histPower = TRAIN_LOG.Power(validEps);
    histSwitch = TRAIN_LOG.Switch(validEps);
    histReward = trainingStats.EpisodeReward; 
    
    window = 50; % Moving average window size

    % === FIGURE 1: REWARD ===
    figure('Name', 'Metric 1: Average Reward', 'Color', 'w', 'Position', [100 500 600 400]);
    plot(movmean(histReward, window), 'LineWidth', 2, 'Color', 'b');
    title('Training Progress: Average Reward'); 
    ylabel('Total Reward'); 
    xlabel('Episode');
    grid on; 
    xlim([0 max(validEps)]);

    % === FIGURE 2: POWER CONSUMPTION ===
    figure('Name', 'Metric 2: Power Consumption', 'Color', 'w', 'Position', [750 500 600 400]);
    plot(movmean(histPower, window), 'LineWidth', 2, 'Color', [0.85 0.33 0.1]); % Orange
    title('Energy Efficiency: Average Power (Watts)'); 
    ylabel('Power (W)'); 
    xlabel('Episode');
    grid on; 
    xlim([0 max(validEps)]);

    % === FIGURE 3: SWITCHING EVENTS ===
    figure('Name', 'Metric 3: Switching Events', 'Color', 'w', 'Position', [400 50 600 400]);
    plot(movmean(histSwitch, window), 'LineWidth', 2, 'Color', [0.47 0.67 0.19]); % Green
    title('Network Stability: Switching Events per Episode'); 
    ylabel('Number of Switches'); 
    xlabel('Episode'); 
    grid on; 
    xlim([0 max(validEps)]);
    
    drawnow;
    
    save(saveAgentPath, 'agent', 'trainingStats', 'params', 'TRAIN_LOG', '-v7.3');
    fprintf('Model & Metrics Saved.\n');
    
else
    fprintf('\nLoading Pre-trained Agent...\n');
    load(saveAgentPath, 'agent');
end

%% 5. EVALUATION
% -------------------------------------------------------------------------
fprintf('\nEvaluating Final Policy...\n');
runEvaluation(agent, params);

%% ========================================================================
%  LOCAL FUNCTIONS: ENVIRONMENT LOGIC
%  ========================================================================
function [NextObs, Reward, IsDone, LoggedSignals] = envStepRealistic(Action, LoggedSignals, params)
    % Access Global Log to track stats during 'train' execution
    global TRAIN_LOG;

    if isempty(LoggedSignals) || ~isfield(LoggedSignals, 'step')
        [~, LoggedSignals] = envResetRealistic(params);
    end
    
    if iscell(Action), Action = Action{1}; end
    Action = double(Action);
    actMask = double(bitget(uint32(Action), 1:params.Nsbs)');
    if sum(actMask) == 0, actMask(1) = 1; end 
    
    % 1. Traffic
    [activeUsers, usersPerSbs] = generateTraffic(LoggedSignals.step, actMask, params);
    
    % 2. Physics
    [totalSysTput, loads] = calculatePhysics(actMask, usersPerSbs, params);
    
    % 3. KPIs
    [QoS_pct, totalPowerW, latency_ms] = calculateKPIs(actMask, loads, usersPerSbs, activeUsers, params);
    
    % 4. Reward & Metrics
    % Calculate Switch Count
    currentSwitch = sum(abs(LoggedSignals.prevActionVec - actMask));
    
    % --- LOGGING ACCUMULATION ---
    % We accumulate these values in the struct, then average them at the end of the episode (in LoggedSignals check)
    LoggedSignals.SumPower = LoggedSignals.SumPower + totalPowerW;
    LoggedSignals.SumSwitch = LoggedSignals.SumSwitch + currentSwitch;

    score_QoS       = params.alpha * (QoS_pct / 100);
    penalty_Power   = params.beta  * (totalPowerW / 1000);
    penalty_Latency = params.gamma * (latency_ms / 1000);
    penalty_Switch  = params.delta * currentSwitch;
    
    Reward = score_QoS - penalty_Power - penalty_Latency - penalty_Switch;
    
    % 5. State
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
    
    % --- FINALIZE EPISODE LOGGING ---
    if IsDone && ~isempty(TRAIN_LOG) && TRAIN_LOG.EpCount > 0
        % Store the average for this episode in the global array
        % Use min(EpCount, MaxEpisodes) to prevent index errors
        idx = TRAIN_LOG.EpCount;
        if idx <= length(TRAIN_LOG.Power)
            TRAIN_LOG.Power(idx) = LoggedSignals.SumPower / params.episodeLen;
            TRAIN_LOG.Switch(idx) = LoggedSignals.SumSwitch;
        end
    end
end

function [InitialObs, LoggedSignals] = envResetRealistic(params)
    global TRAIN_LOG;
    
    % Increment Episode Count on Reset
    if ~isempty(TRAIN_LOG)
        TRAIN_LOG.EpCount = TRAIN_LOG.EpCount + 1;
    end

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
    
    % [NEW] Init Accumulators
    LoggedSignals.SumPower      = 0;
    LoggedSignals.SumSwitch     = 0;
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
    Ns = params.Nsbs;
    sbsCoords = (0:(Ns-1))' * params.InterSiteDist;
    loads = zeros(Ns, 1);
    totalSystemThroughput = 0;
    for i = 1:Ns
        sbsCapacityMbps = 0;
        if actMask(i) == 1 && usersPerSbs(i) > 0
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
                userBits = bwPerUser * log2(1 + sinr);
                sbsCapacityMbps = sbsCapacityMbps + (userBits / 1e6);
            end
            totalSystemThroughput = totalSystemThroughput + sbsCapacityMbps;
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

function runEvaluation(agent, params)
    evalEpisodes = 10;
    sumQoS = 0; sumEE = 0;
    sumSwitches = 0; sumPower = 0; 
    
    for i = 1:evalEpisodes
        [obs, Logged] = envResetRealistic(params);
        epBits = 0; epJoules = 0; epSw = 0;
        
        while true
            action = getAction(agent, obs);
            
            % Track switches during evaluation
            if iscell(action), actVal = action{1}; else, actVal = action; end
            actVal = double(actVal);
            actMask = double(bitget(uint32(actVal), 1:params.Nsbs)');
            if sum(actMask) == 0, actMask(1) = 1; end
            
            epSw = epSw + sum(abs(Logged.prevActionVec - actMask));

            [obs, ~, done, Logged] = envStepRealistic(action, Logged, params);
            
            dt = params.dtMinutes*60;
            epBits = epBits + (Logged.lastThroughput*1e6*dt);
            epJoules = epJoules + (Logged.lastPower*dt);
            sumQoS = sumQoS + Logged.lastQoS;
            
            if done, break; end
        end
        sumEE = sumEE + (epBits/max(1,epJoules));
        sumSwitches = sumSwitches + epSw;
        sumPower = sumPower + (epJoules / (params.episodeLen * dt)); % Avg Power (W)
    end
    
    % Detailed Evaluation Print
    fprintf('---------------------------------------------------\n');
    fprintf('FINAL RESULTS (Avg over %d episodes)\n', evalEpisodes);
    fprintf('---------------------------------------------------\n');
    fprintf('Avg QoS (C):           %.2f%%\n', sumQoS/(evalEpisodes*params.episodeLen));
    fprintf('Avg EE (C):    %.2f Bits/Joule\n', sumEE/evalEpisodes);
    fprintf('Avg Power Consump: %.2f Watts\n', sumPower/evalEpisodes);
    fprintf('Avg Switch Events: %.1f per episode\n', sumSwitches/evalEpisodes);
    fprintf('---------------------------------------------------\n');
end