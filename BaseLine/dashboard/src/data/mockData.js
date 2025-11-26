// mockData.js
// This file simulates the output from experiments_utils.py for the React Dashboard.

export const mockExperiments = [
  {
    id: "exp_001",
    modelName: "GPT-4",
    batchSize: 32,
    isOptimized: true,
    globalMetrics: {
      accuracy: 0.87,
      f1Micro: 0.86,
      f1Macro: 0.85,
      totalDocs: 2,
      totalPairs: 150,
      totalTime: 45.2,
      perClassMetrics: {
        BEFORE: { p: 0.88, r: 0.90, f1: 0.89 },
        AFTER: { p: 0.85, r: 0.82, f1: 0.83 },
        SIMULTANEOUS: { p: 0.92, r: 0.88, f1: 0.90 },
        INCLUDES: { p: 0.78, r: 0.75, f1: 0.76 },
        IS_INCLUDED: { p: 0.80, r: 0.82, f1: 0.81 },
        VAGUE: { p: 0.65, r: 0.70, f1: 0.67 }
      },
      // Simplified 6x6 matrix corresponding to the relations above
      confusionMatrix: [
        [45, 2, 1, 0, 1, 1], // Gold: BEFORE
        [3, 40, 0, 1, 2, 2], // Gold: AFTER
        [0, 1, 35, 0, 0, 2], // Gold: SIMULTANEOUS
        [1, 0, 0, 20, 3, 2], // Gold: INCLUDES
        [0, 2, 0, 2, 22, 1], // Gold: IS_INCLUDED
        [1, 3, 2, 1, 1, 15]  // Gold: VAGUE
      ],
      relationLabels: ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"]
    },
    documents: [
      {
        id: "doc_101",
        name: "ABC19980108.1830.0711.tml",
        text_content: "John arrived in London yesterday at 5 PM. He had left Paris earlier that morning.",
        metrics: {
          accuracy: 0.89,
          f1: 0.88,
          precision: 0.90,
          recall: 0.87
        },
        confusion_matrix: [
          [10, 1, 0, 0, 0, 0],
          [0, 8, 0, 0, 0, 1],
          [0, 0, 5, 0, 0, 0],
          [0, 0, 0, 4, 1, 0],
          [0, 0, 0, 0, 6, 0],
          [0, 1, 0, 0, 0, 3]
        ],
        run_data: {
          contradiction_counter: 2,
          number_of_iterations: 3,
          predictions_responses: JSON.stringify({"tlink_1": "Reasoning..."}),
          groups: {
            direct_predictions: ["pair_1", "pair_2"],
            inferred_tlinks: ["pair_3"],
            corrected_tlinks: ["pair_4"]
          }
        },
        pairs: [
          {
            id: "pair_1",
            entity1: { text: "arrived", start: 5, end: 12, id: "e1" },
            entity2: { text: "yesterday", start: 23, end: 32, id: "t1" },
            gold_relation: "IS_INCLUDED",
            pred_relation: "IS_INCLUDED",
            source_group: "direct_predictions"
          },
          {
            id: "pair_2",
            entity1: { text: "left", start: 49, end: 53, id: "e2" },
            entity2: { text: "arrived", start: 5, end: 12, id: "e1" },
            gold_relation: "BEFORE",
            pred_relation: "BEFORE",
            source_group: "direct_predictions"
          },
          {
            id: "pair_3",
            entity1: { text: "left", start: 49, end: 53, id: "e2" },
            entity2: { text: "morning", start: 73, end: 80, id: "t2" },
            gold_relation: "IS_INCLUDED",
            pred_relation: "IS_INCLUDED",
            source_group: "inferred_tlinks"
          },
          {
            id: "pair_4",
            entity1: { text: "morning", start: 73, end: 80, id: "t2" },
            entity2: { text: "yesterday", start: 23, end: 32, id: "t1" },
            gold_relation: "IS_INCLUDED",
            pred_relation: "IS_INCLUDED", // Corrected from something else
            source_group: "corrected_tlinks"
          }
        ]
      },
      {
        id: "doc_102",
        name: "APW19980213.1310.tml",
        text_content: "The meeting began at noon. By 2 PM, the agreement was signed.",
        metrics: {
          accuracy: 0.85,
          f1: 0.82,
          precision: 0.83,
          recall: 0.81
        },
        confusion_matrix: [
          [8, 1, 0, 0, 0, 0],
          [1, 7, 0, 0, 0, 0],
          [0, 0, 4, 0, 0, 1],
          [0, 0, 0, 3, 0, 0],
          [0, 1, 0, 0, 5, 0],
          [0, 0, 1, 0, 0, 2]
        ],
        run_data: {
          contradiction_counter: 0,
          number_of_iterations: 1,
          predictions_responses: "No contradictions found. All links consistent.",
          groups: {
            direct_predictions: ["pair_5", "pair_6"],
            inferred_tlinks: [],
            corrected_tlinks: []
          }
        },
        pairs: [
          {
            id: "pair_5",
            entity1: { text: "began", start: 12, end: 17, id: "e3" },
            entity2: { text: "noon", start: 21, end: 25, id: "t3" },
            gold_relation: "IS_INCLUDED",
            pred_relation: "IS_INCLUDED",
            source_group: "direct_predictions"
          },
          {
            id: "pair_6",
            entity1: { text: "signed", start: 54, end: 60, id: "e4" },
            entity2: { text: "began", start: 12, end: 17, id: "e3" },
            gold_relation: "AFTER",
            pred_relation: "AFTER",
            source_group: "direct_predictions"
          }
        ]
      }
    ]
  },
  {
    id: "exp_002",
    modelName: "Llama-3",
    batchSize: 16,
    isOptimized: false,
    globalMetrics: {
      accuracy: 0.75,
      f1Micro: 0.74,
      f1Macro: 0.72,
      totalDocs: 2,
      totalPairs: 150,
      totalTime: 60.5,
      perClassMetrics: {
        BEFORE: { p: 0.78, r: 0.80, f1: 0.79 },
        AFTER: { p: 0.75, r: 0.72, f1: 0.73 },
        SIMULTANEOUS: { p: 0.82, r: 0.78, f1: 0.80 },
        INCLUDES: { p: 0.68, r: 0.65, f1: 0.66 },
        IS_INCLUDED: { p: 0.70, r: 0.72, f1: 0.71 },
        VAGUE: { p: 0.55, r: 0.60, f1: 0.57 }
      },
      confusionMatrix: [
        [40, 5, 2, 1, 1, 1],
        [4, 35, 2, 2, 2, 3],
        [1, 2, 30, 1, 1, 3],
        [2, 1, 1, 18, 2, 2],
        [1, 3, 1, 3, 18, 1],
        [2, 4, 2, 1, 2, 10]
      ],
      relationLabels: ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"]
    },
    documents: [
      {
        id: "doc_201",
        name: "ABC19980108.1830.0711.tml",
        text_content: "John arrived in London yesterday at 5 PM. He had left Paris earlier that morning.",
        metrics: {
          accuracy: 0.78,
          f1: 0.76,
          precision: 0.77,
          recall: 0.75
        },
        confusion_matrix: [
          [8, 2, 1, 0, 0, 0],
          [1, 7, 0, 0, 0, 1],
          [0, 1, 4, 0, 0, 0],
          [0, 0, 1, 3, 1, 0],
          [0, 0, 0, 1, 5, 0],
          [0, 1, 1, 0, 0, 2]
        ],
        run_data: {
          contradiction_counter: 5,
          number_of_iterations: 5,
          predictions_responses: "Analysis... Found conflicts... Retrying...",
          groups: {
            direct_predictions: ["pair_1", "pair_2"],
            inferred_tlinks: [],
            corrected_tlinks: []
          }
        },
        pairs: [
          {
            id: "pair_1",
            entity1: { text: "arrived", start: 5, end: 12, id: "e1" },
            entity2: { text: "yesterday", start: 23, end: 32, id: "t1" },
            gold_relation: "IS_INCLUDED",
            pred_relation: "IS_INCLUDED",
            source_group: "direct_predictions"
          },
          {
            id: "pair_2",
            entity1: { text: "left", start: 49, end: 53, id: "e2" },
            entity2: { text: "arrived", start: 5, end: 12, id: "e1" },
            gold_relation: "BEFORE",
            pred_relation: "AFTER", // Error
            source_group: "direct_predictions"
          }
        ]
      }
    ]
  }
];

