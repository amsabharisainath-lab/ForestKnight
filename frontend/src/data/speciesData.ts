export type Species = {
    id: string
    commonName: string
    scientificName: string
    category: string
    region: string
    status: string
}

export const speciesData: Species[] = [
    {
        id: 'FK001',
        commonName: 'Nilgiri Tahr',
        scientificName: 'Nilgiritragus hylocrius',
        category: 'Mammal',
        region: 'Western Ghats',
        status: 'Endangered'
    },
    {
        id: 'FK002',
        commonName: 'Lion-tailed Macaque',
        scientificName: 'Macaca silenus',
        category: 'Mammal',
        region: 'Western Ghats',
        status: 'Endangered'
    },
    {
        id: 'FK003',
        commonName: 'Malabar Giant Squirrel',
        scientificName: 'Ratufa indica',
        category: 'Mammal',
        region: 'Western Ghats',
        status: 'Least Concern'
    },
    {
        id: 'FK004',
        commonName: 'Great Hornbill',
        scientificName: 'Buceros bicornis',
        category: 'Bird',
        region: 'Western Ghats',
        status: 'Vulnerable'
    },
    {
        id: 'FK005',
        commonName: 'Nilgiri Langur',
        scientificName: 'Semnopithecus johnii',
        category: 'Mammal',
        region: 'Western Ghats',
        status: 'Vulnerable'
    },
    {
        id: 'FK006',
        commonName: 'Indian Peafowl',
        scientificName: 'Pavo cristatus',
        category: 'Bird',
        region: 'Indian Subcontinent',
        status: 'Least Concern'
    }
]