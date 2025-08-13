%% 0. ワークスペースとコマンドウィンドウのクリア
clear;
clc;
%% 1. 環境の準備と定義
% =================================================================

% モデル名とRL Agentブロックのパスを指定
modelName = 'PoleCart_MB'; % ★ あなたのSimulinkモデル名に合わせてください
agentBlock = [modelName, '/RL Agent'];

% --- ★ここから修正・追加★ ---

% 観測仕様を手動で定義
% 状態量4つ (台車位置, 台車速度, ポール角度, ポール角速度)
% 名前を付けておくと後で分かりやすい
obsInfo = rlNumericSpec([4 1], ...
    'Name', {'Cart Position', 'Cart Velocity', 'Pole Angle', 'Pole Angular Velocity'});

% 行動仕様を手動で定義
% 行動は1つ (台車に加える力)
% 上限と下限を設定しておくことが重要
actInfo = rlNumericSpec([1 1], ...
    'LowerLimit', -10, ... % 台車に加える力の最小値 (-10N)
    'UpperLimit',  10);  % 台車に加える力の最大値 ( 10N)


% Simulinkモデルから学習環境を作成
% ★★★ rlSimulinkEnv に、手動で定義した仕様を渡す ★★★
env = rlSimulinkEnv(modelName, agentBlock, obsInfo, actInfo);


% --- ★ここまで修正・追加★ ---


% 乱数シードを固定（結果の再現性を確保するため）
rng(0);


%% 2. エージェントの作成 (DDPGエージェント)
% ... (ここから下のコードは変更なし) ...
% =================================================================
% (以下、前回のスクリプトと同じ内容)

% --- ニューラルネットワークの定義 (Deep Learning Toolbox) ---
% 状態パス (観測から特徴量へ)
statePath = [
    featureInputLayer(obsInfo.Dimension(1), 'Normalization', 'none', 'Name', 'observation')
    fullyConnectedLayer(128, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(64, 'Name', 'fc2')
];

% 行動パス (行動から特徴量へ)
actionPath = [
    featureInputLayer(actInfo.Dimension(1), 'Normalization', 'none', 'Name', 'action')
    fullyConnectedLayer(64, 'Name', 'fc3')
];

% クリティック（状態価値を評価するネットワーク）の作成
% 状態パスと行動パスを結合
criticNetwork = layerGraph(statePath);
criticNetwork = addLayers(criticNetwork, actionPath);
% criticNetwork = connectLayers(criticNetwork, 'fc2', 'fc3', 'nearest');
criticNetwork = addLayers(criticNetwork, [
    additionLayer(2, 'Name', 'add')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(1, 'Name', 'output')
]);
criticNetwork = connectLayers(criticNetwork, 'fc2', 'add/in1');
criticNetwork = connectLayers(criticNetwork, 'fc3', 'add/in2');


% クリティックのオプション設定とオブジェクト作成
criticOptions = rlRepresentationOptions('LearnRate', 1e-3, 'GradientThreshold', 1);
critic = rlQValueRepresentation(criticNetwork, obsInfo, actInfo, 'Observation', {'observation'}, 'Action', {'action'}, criticOptions);

% アクター（行動を決定するネットワーク）の作成
actorNetwork = [
    featureInputLayer(obsInfo.Dimension(1), 'Normalization', 'none', 'Name', 'observation')
    fullyConnectedLayer(64, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(32, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'fc3')
    tanhLayer('Name', 'tanh') % 出力を-1～1の範囲にする
    scalingLayer('Name','action_scaled', 'Scale', max(actInfo.UpperLimit)) % 行動の範囲にスケーリング
];

% アクターのオプション設定とオブジェクト作成
actorOptions = rlRepresentationOptions('LearnRate', 1e-4, 'GradientThreshold', 1);
actor = rlDeterministicActorRepresentation(actorNetwork, obsInfo, actInfo, 'Observation', {'observation'}, 'Action', {'action_scaled'}, actorOptions);


% --- DDPGエージェントの組み立て ---
agentOptions = rlDDPGAgentOptions(...
    'SampleTime', 0.02, ...
    'TargetSmoothFactor', 1e-3, ...
    'DiscountFactor', 0.99, ...
    'MiniBatchSize', 128, ...
    'ExperienceBufferLength', 1e6);
agentOptions.NoiseOptions.Variance = 0.4;
agentOptions.NoiseOptions.VarianceDecayRate = 1e-5;

% ここで agentObj 変数が作成される！
agentObj = rlDDPGAgent(actor, critic, agentOptions);


%% 3. 学習の実行
% =================================================================

% 学習オプションの設定
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 5000, ...            % 最大エピソード数
    'MaxStepsPerEpisode', 500, ...      % 1エピソードの最大ステップ数
    'ScoreAveragingWindowLength', 20, ...
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', 480, ...       % この平均報酬を超えたら学習終了
    'SaveAgentCriteria', 'EpisodeReward', ...
    'SaveAgentValue', 490, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'UseParallel', true);

% 学習の開始
trainingStats = train(agentObj, env, trainOpts);