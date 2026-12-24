export type Discovery = {
    id: string
    cluster: string
    modality: string
    noveltyScore: number
    priority: string
    status: string
    explanation: string
    nearestExamples: string[]
}

export const discoveryData: Discovery[] = [
    {
        id: 'OBS-001',
        cluster: 'CL-04',
        modality: 'Audio',
        noveltyScore: 94,
        priority: 'High',
        status: 'Unfamiliar',
        explanation: 'Acoustic embedding differs from the available reference examples.',
        nearestExamples: ['Malabar Whistling Thrush', 'Nilgiri Flycatcher']
    },
    {
        id: 'OBS-002',
        cluster: 'CL-02',
        modality: 'Image',
        noveltyScore: 82,
        priority: 'High',
        status: 'Unfamiliar',
        explanation: 'Visual features show a notable distance from known reference samples.',
        nearestExamples: ['Nilgiri Langur', 'Lion-tailed Macaque']
    },
    {
        id: 'OBS-003',
        cluster: 'CL-04',
        modality: 'Audio',
        noveltyScore: 71,
        priority: 'Medium',
        status: 'Ambiguous',
        explanation: 'The acoustic evidence has partial similarity to known species.',
        nearestExamples: ['Great Hornbill']
    },
    {
        id: 'OBS-004',
        cluster: 'CL-07',
        modality: 'Multimodal',
        noveltyScore: 88,
        priority: 'High',
        status: 'Unfamiliar',
        explanation: 'Audio and visual evidence require further cross-modal investigation.',
        nearestExamples: ['Nilgiri Tahr']
    }
]