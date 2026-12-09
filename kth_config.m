function cfg = kth_config()
%KTH_CONFIG Settings shared by every script in this project.
%   All values follow the original 2021 project report unless noted.

here = fileparts(mfilename('fullpath'));

% Where the KTH videos live: one folder per action, as unzipped from
% https://www.csc.kth.se/cvap/actions/
cfg.datasetDir = fullfile(here, '..', 'KTH-dataset');

% Order matters: it defines the numeric labels (1 = Boxing, ...), the same
% order the original Recognize script used.
cfg.classes = {'boxing', 'handclapping', 'handwaving', 'jogging', 'running', 'walking'};
cfg.classNames = {'Boxing', 'Hand Clapping', 'Hand Waving', 'Jogging', 'Running', 'Walking'};

% Frames
cfg.wantedFrames = 30;      % frames used per video
cfg.frameStart = 1;         % original read frames 1..30
cfg.frameSize = [256 256];  % frames were resized to 256x256

% Interest-point detector (values from the report's appendix)
cfg.nptsmax = 40;           % points kept per frame = feature length
cfg.kparam = 0.04;          % Harris sensitivity k
cfg.pointtype = 1;          % 1 = corners (positive Harris response)
cfg.sxl2 = 4;               % variance of the derivative Gaussian
cfg.sxi2 = 2 * cfg.sxl2;    % variance of the integration Gaussian

% Classifier
cfg.numNeighbors = 1;       % ClassificationKNN.fit default, as in the original

% Train/test split by person, following the standard KTH protocol
% (Schuldt et al., ICPR 2004): training + validation persons for training,
% the nine test persons for testing. No person appears in both sets.
cfg.trainPersons = [11:18, 19:21, 23:25, 1, 4];
cfg.testPersons  = [2, 3, 5:10, 22];

% Generated files
cfg.featureCache = fullfile(here, 'AllFeatures.mat');
cfg.trainFile    = fullfile(here, 'TrainFeat.mat');
cfg.resultsDir   = fullfile(here, 'results');
end
