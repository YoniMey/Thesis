import realData from './realData.generated.json';

export const RELATION_LABELS = ['BEFORE', 'AFTER', 'SIMULTANEOUS', 'VAGUE'];
export const EXPERIMENT_RESULT_SOURCES = realData?.sources ?? {};

const hasArray = (value) => Array.isArray(value) && value.length > 0;

export const DATA_AVAILABILITY = {
  exp1a: hasArray(realData?.exp1aData?.features),
  exp1b: false,
  exp2: hasArray(realData?.exp2Data?.calibrators),
  exp3: hasArray(realData?.exp3Runs),
  exp4: hasArray(realData?.exp4Runs),
  exp56: hasArray(realData?.exp56Data?.runs)
    || realData?.exp56Data?.oracleRun != null
    || realData?.exp56Data?.randomRun != null,
  exp7: hasArray(realData?.exp7Data?.runs),
  exp8: hasArray(realData?.exp8Runs),
  exp9: hasArray(realData?.exp9Data?.variants),
  exp10: false,
  exp11: false,
  exp12: false,
};

export const exp1aData = DATA_AVAILABILITY.exp1a ? realData.exp1aData : null;
export const exp1bData = DATA_AVAILABILITY.exp1b ? realData.exp1bData : null;
export const exp2Data = DATA_AVAILABILITY.exp2 ? realData.exp2Data : null;
export const exp3Runs = DATA_AVAILABILITY.exp3 ? realData.exp3Runs : [];
export const exp4Runs = DATA_AVAILABILITY.exp4 ? realData.exp4Runs : [];
export const exp56Data = DATA_AVAILABILITY.exp56 ? realData.exp56Data : null;
export const exp7Data = DATA_AVAILABILITY.exp7 ? realData.exp7Data : null;
export const exp8Runs = DATA_AVAILABILITY.exp8 ? realData.exp8Runs : [];
export const exp9Data = DATA_AVAILABILITY.exp9 ? realData.exp9Data : null;
export const exp10Data = DATA_AVAILABILITY.exp10 ? realData.exp10Data : null;
export const exp11Data = DATA_AVAILABILITY.exp11 ? realData.exp11Data : null;
export const exp12Data = DATA_AVAILABILITY.exp12 ? realData.exp12Data : null;
