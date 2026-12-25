#include "scoria_tok.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _MSC_VER
#define fseek64 _fseeki64
#else
#define fseek64 fseeko
#endif

/* Unicode classes from llama.cpp unicode-data.cpp, packed (range_start << 3) | cls.
 * cls: 0 no flags, 1 \p{L}, 2 \p{M}, 3 \p{N}, 4 other defined/undefined. */
static const uint32_t k_ucls[1904] = {
    0x4,0x183,0x1d4,0x209,0x2dc,0x309,0x3dc,0x551,0x55c,0x593,0x5a4,0x5a9,
    0x5b4,0x5cb,0x5d1,0x5dc,0x5e3,0x5fc,0x601,0x6bc,0x6c1,0x7bc,0x7c1,0x1614,
    0x1631,0x1694,0x1701,0x172c,0x1761,0x176c,0x1771,0x177c,0x1802,0x1b81,0x1bac,0x1bb1,
    0x1bc4,0x1bd1,0x1bf4,0x1bf9,0x1c04,0x1c31,0x1c3c,0x1c41,0x1c5c,0x1c61,0x1c6c,0x1c71,
    0x1d14,0x1d19,0x1fb4,0x1fb9,0x2414,0x241a,0x2451,0x2984,0x2989,0x2abc,0x2ac9,0x2ad4,
    0x2b01,0x2c4c,0x2c8a,0x2df4,0x2dfa,0x2e04,0x2e0a,0x2e1c,0x2e22,0x2e34,0x2e3a,0x2e44,
    0x2e81,0x2f5c,0x2f79,0x2f9c,0x3082,0x30dc,0x3101,0x325a,0x3303,0x3354,0x3371,0x3382,
    0x3389,0x36a4,0x36a9,0x36b2,0x36ec,0x36fa,0x3729,0x373a,0x374c,0x3752,0x3771,0x3783,
    0x37d1,0x37ec,0x37f9,0x3804,0x3881,0x388a,0x3891,0x3982,0x3a5c,0x3a69,0x3d32,0x3d89,
    0x3d94,0x3e03,0x3e51,0x3f5a,0x3fa1,0x3fb4,0x3fd1,0x3fdc,0x3fea,0x3ff4,0x4001,0x40b2,
    0x40d1,0x40da,0x4121,0x412a,0x4141,0x414a,0x4174,0x4201,0x42ca,0x42e4,0x4301,0x435c,
    0x4381,0x4444,0x4449,0x447c,0x44c2,0x4501,0x4652,0x4714,0x471a,0x4821,0x49d2,0x49e9,
    0x49f2,0x4a81,0x4a8a,0x4ac1,0x4b12,0x4b24,0x4b33,0x4b84,0x4b89,0x4c0a,0x4c24,0x4c29,
    0x4c6c,0x4c79,0x4c8c,0x4c99,0x4d4c,0x4d51,0x4d8c,0x4d91,0x4d9c,0x4db1,0x4dd4,0x4de2,
    0x4de9,0x4df2,0x4e2c,0x4e3a,0x4e4c,0x4e5a,0x4e71,0x4e7c,0x4eba,0x4ec4,0x4ee1,0x4ef4,
    0x4ef9,0x4f12,0x4f24,0x4f33,0x4f81,0x4f94,0x4fa3,0x4fd4,0x4fe1,0x4fec,0x4ff2,0x4ffc,
    0x500a,0x5024,0x5029,0x505c,0x5079,0x508c,0x5099,0x514c,0x5151,0x518c,0x5191,0x51a4,
    0x51a9,0x51bc,0x51c1,0x51d4,0x51e2,0x51ec,0x51f2,0x521c,0x523a,0x524c,0x525a,0x5274,
    0x528a,0x5294,0x52c9,0x52ec,0x52f1,0x52fc,0x5333,0x5382,0x5391,0x53aa,0x53b4,0x540a,
    0x5424,0x5429,0x5474,0x5479,0x5494,0x5499,0x554c,0x5551,0x558c,0x5591,0x55a4,0x55a9,
    0x55d4,0x55e2,0x55e9,0x55f2,0x5634,0x563a,0x5654,0x565a,0x5674,0x5681,0x568c,0x5701,
    0x5712,0x5724,0x5733,0x5784,0x57c9,0x57d2,0x5804,0x580a,0x5824,0x5829,0x586c,0x5879,
    0x588c,0x5899,0x594c,0x5951,0x598c,0x5991,0x59a4,0x59a9,0x59d4,0x59e2,0x59e9,0x59f2,
    0x5a2c,0x5a3a,0x5a4c,0x5a5a,0x5a74,0x5aaa,0x5ac4,0x5ae1,0x5af4,0x5af9,0x5b12,0x5b24,
    0x5b33,0x5b84,0x5b89,0x5b93,0x5bc4,0x5c12,0x5c19,0x5c24,0x5c29,0x5c5c,0x5c71,0x5c8c,
    0x5c91,0x5cb4,0x5cc9,0x5cdc,0x5ce1,0x5cec,0x5cf1,0x5d04,0x5d19,0x5d2c,0x5d41,0x5d5c,
    0x5d71,0x5dd4,0x5df2,0x5e1c,0x5e32,0x5e4c,0x5e52,0x5e74,0x5e81,0x5e8c,0x5eba,0x5ec4,
    0x5f33,0x5f9c,0x6002,0x6029,0x606c,0x6071,0x608c,0x6091,0x614c,0x6151,0x61d4,0x61e2,
    0x61e9,0x61f2,0x622c,0x6232,0x624c,0x6252,0x6274,0x62aa,0x62bc,0x62c1,0x62dc,0x62e9,
    0x62f4,0x6301,0x6312,0x6324,0x6333,0x6384,0x63c3,0x63fc,0x6401,0x640a,0x6424,0x6429,
    0x646c,0x6471,0x648c,0x6491,0x654c,0x6551,0x65a4,0x65a9,0x65d4,0x65e2,0x65e9,0x65f2,
    0x662c,0x6632,0x664c,0x6652,0x6674,0x66aa,0x66bc,0x66e9,0x66fc,0x6701,0x6712,0x6724,
    0x6733,0x6784,0x6789,0x679a,0x67a4,0x6802,0x6821,0x686c,0x6871,0x688c,0x6891,0x69da,
    0x69e9,0x69f2,0x6a2c,0x6a32,0x6a4c,0x6a52,0x6a71,0x6a7c,0x6aa1,0x6aba,0x6ac3,0x6af9,
    0x6b12,0x6b24,0x6b33,0x6bcc,0x6bd1,0x6c04,0x6c0a,0x6c24,0x6c29,0x6cbc,0x6cd1,0x6d94,
    0x6d99,0x6de4,0x6de9,0x6df4,0x6e01,0x6e3c,0x6e52,0x6e5c,0x6e7a,0x6eac,0x6eb2,0x6ebc,
    0x6ec2,0x6f04,0x6f33,0x6f84,0x6f92,0x6fa4,0x7009,0x718a,0x7191,0x71a2,0x71dc,0x7201,
    0x723a,0x727c,0x7283,0x72d4,0x7409,0x741c,0x7421,0x742c,0x7431,0x745c,0x7461,0x7524,
    0x7529,0x7534,0x7539,0x758a,0x7591,0x75a2,0x75e9,0x75f4,0x7601,0x762c,0x7631,0x763c,
    0x7642,0x767c,0x7683,0x76d4,0x76e1,0x7704,0x7801,0x780c,0x78c2,0x78d4,0x7903,0x79a4,
    0x79aa,0x79b4,0x79ba,0x79c4,0x79ca,0x79d4,0x79f2,0x7a01,0x7a44,0x7a49,0x7b6c,0x7b8a,
    0x7c2c,0x7c32,0x7c41,0x7c6a,0x7cc4,0x7cca,0x7dec,0x7e32,0x7e3c,0x8001,0x815a,0x81f9,
    0x8203,0x8254,0x8281,0x82b2,0x82d1,0x82f2,0x8309,0x8312,0x8329,0x833a,0x8371,0x838a,
    0x83a9,0x8412,0x8471,0x847a,0x8483,0x84d2,0x84f4,0x8501,0x8634,0x8639,0x8644,0x8669,
    0x8674,0x8681,0x87dc,0x87e1,0x924c,0x9251,0x9274,0x9281,0x92bc,0x92c1,0x92cc,0x92d1,
    0x92f4,0x9301,0x944c,0x9451,0x9474,0x9481,0x958c,0x9591,0x95b4,0x95c1,0x95fc,0x9601,
    0x960c,0x9611,0x9634,0x9641,0x96bc,0x96c1,0x988c,0x9891,0x98b4,0x98c1,0x9adc,0x9aea,
    0x9b04,0x9b4b,0x9bec,0x9c01,0x9c84,0x9d01,0x9fb4,0x9fc1,0x9ff4,0xa009,0xb36c,0xb379,
    0xb404,0xb409,0xb4dc,0xb501,0xb75c,0xb773,0xb789,0xb7cc,0xb801,0xb892,0xb8b4,0xb8f9,
    0xb992,0xb9ac,0xba01,0xba92,0xbaa4,0xbb01,0xbb6c,0xbb71,0xbb8c,0xbb92,0xbba4,0xbc01,
    0xbda2,0xbea4,0xbeb9,0xbec4,0xbee1,0xbeea,0xbef4,0xbf03,0xbf54,0xbf83,0xbfd4,0xc05a,
    0xc074,0xc07a,0xc083,0xc0d4,0xc101,0xc3cc,0xc401,0xc42a,0xc439,0xc54a,0xc551,0xc55c,
    0xc581,0xc7b4,0xc801,0xc8fc,0xc902,0xc964,0xc982,0xc9e4,0xca33,0xca81,0xcb74,0xcb81,
    0xcbac,0xcc01,0xcd64,0xcd81,0xce54,0xce83,0xcedc,0xd001,0xd0ba,0xd0e4,0xd101,0xd2aa,
    0xd2fc,0xd302,0xd3ec,0xd3fa,0xd403,0xd454,0xd483,0xd4d4,0xd539,0xd544,0xd582,0xd67c,
    0xd802,0xd829,0xd9a2,0xda29,0xda6c,0xda83,0xdad4,0xdb5a,0xdba4,0xdc02,0xdc19,0xdd0a,
    0xdd71,0xdd83,0xddd1,0xdf32,0xdfa4,0xe001,0xe122,0xe1c4,0xe203,0xe254,0xe269,0xe283,
    0xe2d1,0xe3f4,0xe401,0xe44c,0xe481,0xe5dc,0xe5e9,0xe604,0xe682,0xe69c,0xe6a2,0xe749,
    0xe76a,0xe771,0xe7a2,0xe7a9,0xe7ba,0xe7d1,0xe7dc,0xe801,0xee02,0xf001,0xf8b4,0xf8c1,
    0xf8f4,0xf901,0xfa34,0xfa41,0xfa74,0xfa81,0xfac4,0xfac9,0xfad4,0xfad9,0xfae4,0xfae9,
    0xfaf4,0xfaf9,0xfbf4,0xfc01,0xfdac,0xfdb1,0xfdec,0xfdf1,0xfdfc,0xfe11,0xfe2c,0xfe31,
    0xfe6c,0xfe81,0xfea4,0xfeb1,0xfee4,0xff01,0xff6c,0xff91,0xffac,0xffb1,0xffec,0x10383,
    0x10389,0x10394,0x103a3,0x103d4,0x103f9,0x10403,0x10454,0x10481,0x104ec,0x10682,0x1078c,0x10811,
    0x1081c,0x10839,0x10844,0x10851,0x108a4,0x108a9,0x108b4,0x108c9,0x108f4,0x10921,0x1092c,0x10931,
    0x1093c,0x10941,0x1094c,0x10951,0x10974,0x10979,0x109d4,0x109e1,0x10a04,0x10a29,0x10a54,0x10a71,
    0x10a7c,0x10a83,0x10c19,0x10c2b,0x10c54,0x12303,0x124e4,0x12753,0x12804,0x13bb3,0x13ca4,0x16001,
    0x1672c,0x16759,0x1677a,0x16791,0x167a4,0x167eb,0x167f4,0x16801,0x16934,0x16939,0x16944,0x16969,
    0x16974,0x16981,0x16b44,0x16b79,0x16b84,0x16bfa,0x16c01,0x16cbc,0x16d01,0x16d3c,0x16d41,0x16d7c,
    0x16d81,0x16dbc,0x16dc1,0x16dfc,0x16e01,0x16e3c,0x16e41,0x16e7c,0x16e81,0x16ebc,0x16ec1,0x16efc,
    0x16f02,0x17004,0x17179,0x17184,0x18029,0x1803b,0x18044,0x1810b,0x18152,0x18184,0x18189,0x181b4,
    0x181c3,0x181d9,0x181ec,0x18209,0x184bc,0x184ca,0x184dc,0x184e9,0x18504,0x18509,0x187dc,0x187e1,
    0x18804,0x18829,0x18984,0x18989,0x18c7c,0x18c93,0x18cb4,0x18d01,0x18e04,0x18f81,0x19004,0x19103,
    0x19154,0x19243,0x19284,0x1928b,0x19304,0x19403,0x19454,0x1958b,0x19604,0x1a001,0x26e04,0x27001,
    0x5246c,0x52681,0x527f4,0x52801,0x5306c,0x53081,0x53103,0x53151,0x53164,0x53201,0x5337a,0x5339c,
    0x533a2,0x533f4,0x533f9,0x534f2,0x53501,0x53733,0x53782,0x53794,0x538b9,0x53904,0x53911,0x53c4c,
    0x53c59,0x53e5c,0x53e81,0x53e94,0x53e99,0x53ea4,0x53ea9,0x53ed4,0x53f91,0x54012,0x54019,0x54032,
    0x54039,0x5405a,0x54061,0x5411a,0x54144,0x54162,0x5416c,0x54183,0x541b4,0x54201,0x543a4,0x54402,
    0x54411,0x545a2,0x54634,0x54683,0x546d4,0x54702,0x54791,0x547c4,0x547d9,0x547e4,0x547e9,0x547fa,
    0x54803,0x54851,0x54932,0x54974,0x54981,0x54a3a,0x54aa4,0x54b01,0x54bec,0x54c02,0x54c21,0x54d9a,
    0x54e0c,0x54e79,0x54e83,0x54ed4,0x54f01,0x54f2a,0x54f31,0x54f83,0x54fd1,0x54ffc,0x55001,0x5514a,
    0x551bc,0x55201,0x5521a,0x55221,0x55262,0x55274,0x55283,0x552d4,0x55301,0x553bc,0x553d1,0x553da,
    0x553f1,0x55582,0x55589,0x55592,0x555a9,0x555ba,0x555c9,0x555f2,0x55601,0x5560a,0x55611,0x5561c,
    0x556d9,0x556f4,0x55701,0x5575a,0x55784,0x55791,0x557aa,0x557bc,0x55809,0x5583c,0x55849,0x5587c,
    0x55889,0x558bc,0x55901,0x5593c,0x55941,0x5597c,0x55981,0x55adc,0x55ae1,0x55b54,0x55b81,0x55f1a,
    0x55f5c,0x55f62,0x55f74,0x55f83,0x55fd4,0x56001,0x6bd24,0x6bd81,0x6be3c,0x6be59,0x6bfe4,0x7c801,
    0x7d374,0x7d381,0x7d6d4,0x7d801,0x7d83c,0x7d899,0x7d8c4,0x7d8e9,0x7d8f2,0x7d8f9,0x7d94c,0x7d951,
    0x7d9bc,0x7d9c1,0x7d9ec,0x7d9f1,0x7d9fc,0x7da01,0x7da14,0x7da19,0x7da2c,0x7da31,0x7dd94,0x7de99,
    0x7e9f4,0x7ea81,0x7ec84,0x7ec91,0x7ee44,0x7ef81,0x7efe4,0x7f002,0x7f084,0x7f102,0x7f184,0x7f381,
    0x7f3ac,0x7f3b1,0x7f7ec,0x7f883,0x7f8d4,0x7f909,0x7f9dc,0x7fa09,0x7fadc,0x7fb31,0x7fdfc,0x7fe11,
    0x7fe44,0x7fe51,0x7fe84,0x7fe91,0x7fec4,0x7fed1,0x7feec,0x80001,0x80064,0x80069,0x8013c,0x80141,
    0x801dc,0x801e1,0x801f4,0x801f9,0x80274,0x80281,0x802f4,0x80401,0x807dc,0x8083b,0x809a4,0x80a03,
    0x80bcc,0x80c53,0x80c64,0x80fea,0x80ff4,0x81401,0x814ec,0x81501,0x8168c,0x81702,0x8170b,0x817e4,
    0x81801,0x81903,0x81924,0x81969,0x81a0b,0x81a11,0x81a53,0x81a5c,0x81a81,0x81bb2,0x81bdc,0x81c01,
    0x81cf4,0x81d01,0x81e24,0x81e41,0x81e84,0x81e8b,0x81eb4,0x82001,0x824f4,0x82503,0x82554,0x82581,
    0x826a4,0x826c1,0x827e4,0x82801,0x82944,0x82981,0x82b24,0x82b81,0x82bdc,0x82be1,0x82c5c,0x82c61,
    0x82c9c,0x82ca1,0x82cb4,0x82cb9,0x82d14,0x82d19,0x82d94,0x82d99,0x82dd4,0x82dd9,0x82dec,0x83001,
    0x839bc,0x83a01,0x83ab4,0x83b01,0x83b44,0x83c01,0x83c34,0x83c39,0x83d8c,0x83d91,0x83ddc,0x84001,
    0x84034,0x84041,0x8404c,0x84051,0x841b4,0x841b9,0x841cc,0x841e1,0x841ec,0x841f9,0x842b4,0x842c3,
    0x84301,0x843bc,0x843cb,0x84401,0x844fc,0x8453b,0x84584,0x84701,0x8479c,0x847a1,0x847b4,0x847db,
    0x84801,0x848b3,0x848e4,0x84901,0x849d4,0x84c01,0x84dc4,0x84de3,0x84df1,0x84e03,0x84e84,0x84e93,
    0x85001,0x8500a,0x85024,0x8502a,0x8503c,0x85062,0x85081,0x850a4,0x850a9,0x850c4,0x850c9,0x851b4,
    0x851c2,0x851dc,0x851fa,0x85203,0x8524c,0x85301,0x853eb,0x853fc,0x85401,0x854eb,0x85504,0x85601,
    0x85644,0x85649,0x8572a,0x8573c,0x8575b,0x85784,0x85801,0x859b4,0x85a01,0x85ab4,0x85ac3,0x85b01,
    0x85b9c,0x85bc3,0x85c01,0x85c94,0x85d4b,0x85d84,0x86001,0x8624c,0x86401,0x8659c,0x86601,0x8679c,
    0x867d3,0x86801,0x86922,0x86944,0x86983,0x869d4,0x87303,0x873fc,0x87401,0x87554,0x8755a,0x8756c,
    0x87581,0x87594,0x877ea,0x87801,0x878eb,0x87939,0x87944,0x87981,0x87a32,0x87a8b,0x87aac,0x87b81,
    0x87c12,0x87c34,0x87d81,0x87e2b,0x87e64,0x87f01,0x87fbc,0x88002,0x88019,0x881c2,0x8823c,0x88293,
    0x88382,0x88389,0x8839a,0x883a9,0x883b4,0x883fa,0x88419,0x88582,0x885dc,0x88612,0x8861c,0x88681,
    0x8874c,0x88783,0x887d4,0x88802,0x88819,0x8893a,0x889ac,0x889b3,0x88a04,0x88a21,0x88a2a,0x88a39,
    0x88a44,0x88a81,0x88b9a,0x88ba4,0x88bb1,0x88bbc,0x88c02,0x88c19,0x88d9a,0x88e09,0x88e2c,0x88e4a,
    0x88e6c,0x88e72,0x88e83,0x88ed1,0x88edc,0x88ee1,0x88eec,0x88f0b,0x88fac,0x89001,0x89094,0x89099,
    0x89162,0x891c4,0x891f2,0x891f9,0x8920a,0x89214,0x89401,0x8943c,0x89441,0x8944c,0x89451,0x89474,
    0x89479,0x894f4,0x894f9,0x8954c,0x89581,0x896fa,0x8975c,0x89783,0x897d4,0x89802,0x89824,0x89829,
    0x8986c,0x89879,0x8988c,0x89899,0x8994c,0x89951,0x8998c,0x89991,0x899a4,0x899a9,0x899d4,0x899da,
    0x899e9,0x899f2,0x89a2c,0x89a3a,0x89a4c,0x89a5a,0x89a74,0x89a81,0x89a8c,0x89aba,0x89ac4,0x89ae9,
    0x89b12,0x89b24,0x89b32,0x89b6c,0x89b82,0x89bac,0x8a001,0x8a1aa,0x8a239,0x8a25c,0x8a283,0x8a2d4,
    0x8a2f2,0x8a2f9,0x8a314,0x8a401,0x8a582,0x8a621,0x8a634,0x8a639,0x8a644,0x8a683,0x8a6d4,0x8ac01,
    0x8ad7a,0x8adb4,0x8adc2,0x8ae0c,0x8aec1,0x8aee2,0x8aef4,0x8b001,0x8b182,0x8b20c,0x8b221,0x8b22c,
    0x8b283,0x8b2d4,0x8b401,0x8b55a,0x8b5c1,0x8b5cc,0x8b603,0x8b654,0x8b801,0x8b8dc,0x8b8ea,0x8b964,
    0x8b983,0x8b9e4,0x8ba01,0x8ba3c,0x8c001,0x8c162,0x8c1dc,0x8c501,0x8c703,0x8c79c,0x8c7f9,0x8c83c,
    0x8c849,0x8c854,0x8c861,0x8c8a4,0x8c8a9,0x8c8bc,0x8c8c1,0x8c982,0x8c9b4,0x8c9ba,0x8c9cc,0x8c9da,
    0x8c9f9,0x8ca02,0x8ca09,0x8ca12,0x8ca24,0x8ca83,0x8cad4,0x8cd01,0x8cd44,0x8cd51,0x8ce8a,0x8cec4,
    0x8ced2,0x8cf09,0x8cf14,0x8cf19,0x8cf22,0x8cf2c,0x8d001,0x8d00a,0x8d059,0x8d19a,0x8d1d1,0x8d1da,
    0x8d1fc,0x8d23a,0x8d244,0x8d281,0x8d28a,0x8d2e1,0x8d452,0x8d4d4,0x8d4e9,0x8d4f4,0x8d581,0x8d7cc,
    0x8e001,0x8e04c,0x8e051,0x8e17a,0x8e1bc,0x8e1c2,0x8e201,0x8e20c,0x8e283,0x8e36c,0x8e391,0x8e484,
    0x8e492,0x8e544,0x8e54a,0x8e5bc,0x8e801,0x8e83c,0x8e841,0x8e854,0x8e859,0x8e98a,0x8e9bc,0x8e9d2,
    0x8e9dc,0x8e9e2,0x8e9f4,0x8e9fa,0x8ea31,0x8ea3a,0x8ea44,0x8ea83,0x8ead4,0x8eb01,0x8eb34,0x8eb39,
    0x8eb4c,0x8eb51,0x8ec52,0x8ec7c,0x8ec82,0x8ec94,0x8ec9a,0x8ecc1,0x8eccc,0x8ed03,0x8ed54,0x8f701,
    0x8f79a,0x8f7bc,0x8f802,0x8f811,0x8f81a,0x8f821,0x8f88c,0x8f891,0x8f9a2,0x8f9dc,0x8f9f2,0x8fa1c,
    0x8fa83,0x8fad4,0x8fd81,0x8fd8c,0x8fe03,0x8feac,0x90001,0x91cd4,0x92003,0x9237c,0x92401,0x92a24,
    0x97c81,0x97f8c,0x98001,0x9a184,0x9a202,0x9a209,0x9a23a,0x9a2b4,0xa2001,0xa323c,0xb4001,0xb51cc,
    0xb5201,0xb52fc,0xb5303,0xb5354,0xb5381,0xb55fc,0xb5603,0xb5654,0xb5681,0xb5774,0xb5782,0xb57ac,
    0xb5801,0xb5982,0xb59bc,0xb5a01,0xb5a24,0xb5a83,0xb5ad4,0xb5adb,0xb5b14,0xb5b19,0xb5bc4,0xb5be9,
    0xb5c84,0xb7201,0xb7403,0xb74bc,0xb7801,0xb7a5c,0xb7a7a,0xb7a81,0xb7a8a,0xb7c44,0xb7c7a,0xb7c99,
    0xb7d04,0xb7f01,0xb7f14,0xb7f19,0xb7f22,0xb7f2c,0xb7f82,0xb7f94,0xb8001,0xc3fc4,0xc4001,0xc66b4,
    0xc6801,0xc684c,0xd7f81,0xd7fa4,0xd7fa9,0xd7fe4,0xd7fe9,0xd7ffc,0xd8001,0xd891c,0xd8991,0xd899c,
    0xd8a81,0xd8a9c,0xd8aa9,0xd8ab4,0xd8b21,0xd8b44,0xd8b81,0xd97e4,0xde001,0xde35c,0xde381,0xde3ec,
    0xde401,0xde44c,0xde481,0xde4d4,0xde4ea,0xde4fc,0xe7802,0xe7974,0xe7982,0xe7a3c,0xe8b2a,0xe8b54,
    0xe8b6a,0xe8b9c,0xe8bda,0xe8c1c,0xe8c2a,0xe8c64,0xe8d52,0xe8d74,0xe9212,0xe922c,0xe9603,0xe96a4,
    0xe9703,0xe97a4,0xe9b03,0xe9bcc,0xea001,0xea2ac,0xea2b1,0xea4ec,0xea4f1,0xea504,0xea511,0xea51c,
    0xea529,0xea53c,0xea549,0xea56c,0xea571,0xea5d4,0xea5d9,0xea5e4,0xea5e9,0xea624,0xea629,0xea834,
    0xea839,0xea85c,0xea869,0xea8ac,0xea8b1,0xea8ec,0xea8f1,0xea9d4,0xea9d9,0xea9fc,0xeaa01,0xeaa2c,
    0xeaa31,0xeaa3c,0xeaa51,0xeaa8c,0xeaa91,0xeb534,0xeb541,0xeb60c,0xeb611,0xeb6dc,0xeb6e1,0xeb7dc,
    0xeb7e1,0xeb8ac,0xeb8b1,0xeb9ac,0xeb9b1,0xeba7c,0xeba81,0xebb7c,0xebb81,0xebc4c,0xebc51,0xebd4c,
    0xebd51,0xebe1c,0xebe21,0xebe64,0xebe73,0xec004,0xed002,0xed1bc,0xed1da,0xed36c,0xed3aa,0xed3b4,
    0xed422,0xed42c,0xed4da,0xed504,0xed50a,0xed584,0xef801,0xef8fc,0xef929,0xef95c,0xf0002,0xf003c,
    0xf0042,0xf00cc,0xf00da,0xf0114,0xf011a,0xf012c,0xf0132,0xf015c,0xf0181,0xf0374,0xf047a,0xf0484,
    0xf0801,0xf096c,0xf0982,0xf09b9,0xf09f4,0xf0a03,0xf0a54,0xf0a71,0xf0a7c,0xf1481,0xf1572,0xf157c,
    0xf1601,0xf1762,0xf1783,0xf17d4,0xf2681,0xf2762,0xf2783,0xf27d4,0xf3f01,0xf3f3c,0xf3f41,0xf3f64,
    0xf3f69,0xf3f7c,0xf3f81,0xf3ffc,0xf4001,0xf462c,0xf463b,0xf4682,0xf46bc,0xf4801,0xf4a22,0xf4a59,
    0xf4a64,0xf4a83,0xf4ad4,0xf638b,0xf6564,0xf656b,0xf6584,0xf658b,0xf65ac,0xf680b,0xf6974,0xf697b,
    0xf69f4,0xf7001,0xf7024,0xf7029,0xf7104,0xf7109,0xf711c,0xf7121,0xf712c,0xf7139,0xf7144,0xf7149,
    0xf719c,0xf71a1,0xf71c4,0xf71c9,0xf71d4,0xf71d9,0xf71e4,0xf7211,0xf721c,0xf7239,0xf7244,0xf7249,
    0xf7254,0xf7259,0xf7264,0xf7269,0xf7284,0xf7289,0xf729c,0xf72a1,0xf72ac,0xf72b9,0xf72c4,0xf72c9,
    0xf72d4,0xf72d9,0xf72e4,0xf72e9,0xf72f4,0xf72f9,0xf7304,0xf7309,0xf731c,0xf7321,0xf732c,0xf7339,
    0xf735c,0xf7361,0xf739c,0xf73a1,0xf73c4,0xf73c9,0xf73ec,0xf73f1,0xf73fc,0xf7401,0xf7454,0xf7459,
    0xf74e4,0xf7509,0xf7524,0xf7529,0xf7554,0xf7559,0xf75e4,0xf8803,0xf886c,0xfdf83,0xfdfd4,0x100001,
    0x153704,0x153801,0x15b9d4,0x15ba01,0x15c0f4,0x15c101,0x167514,0x167581,0x175f0c,0x175f81,0x1772f4,0x17c001,
    0x17d0f4,0x180001,0x189a5c,0x189a81,0x191d84,0x700802,0x700f84,0x880000,
};
static const uint32_t k_uws[25] = {0x9,0xa,0xb,0xc,0xd,0x20,0x85,0xa0,0x1680,0x2000,0x2001,0x2002,0x2003,0x2004,0x2005,0x2006,0x2007,0x2008,0x2009,0x200a,0x2028,0x2029,0x202f,0x205f,0x3000};

enum { F_L = 1, F_M = 2, F_N = 4, F_WS = 8, F_ANY = 16 };

static uint8_t cpt_flags(uint32_t c) {
    int cls = 4;
    if (c < 0x110000) {
        size_t lo = 0, hi = sizeof k_ucls / sizeof *k_ucls;
        while (hi - lo > 1) {
            size_t m = (lo + hi) / 2;
            if ((k_ucls[m] >> 3) <= c) lo = m; else hi = m;
        }
        cls = (int)(k_ucls[lo] & 7);
    }
    uint8_t f = cls == 0 ? 0 : (uint8_t)(F_ANY | (cls == 1 ? F_L : cls == 2 ? F_M : cls == 3 ? F_N : 0));
    for (size_t i = 0; i < sizeof k_uws / sizeof *k_uws; i++)
        if (k_uws[i] == c) f |= F_WS | F_ANY;
    return f;
}

/* llama.cpp unicode_cpt_from_utf8 semantics: invalid -> U+FFFD, advance 1 byte */
static uint32_t utf8_next(const uint8_t *s, size_t n, size_t *off) {
    size_t o = *off;
    uint32_t c = s[o], r;
#define CONT(k) ((s[o + (k)] & 0xC0) == 0x80)
    if (!(c & 0x80)) { *off = o + 1; return c; }
    if (c & 0x40) {
        if (!(c & 0x20)) {
            if (o + 1 < n && CONT(1)) {
                r = ((c & 0x1F) << 6) | (s[o + 1] & 0x3F);
                if (r >= 0x80) { *off = o + 2; return r; }
            }
        } else if (!(c & 0x10)) {
            if (o + 2 < n && CONT(1) && CONT(2)) {
                r = ((c & 0x0F) << 12) | ((s[o + 1] & 0x3Fu) << 6) | (s[o + 2] & 0x3F);
                if (r >= 0x800) { *off = o + 3; return r; }
            }
        } else if (!(c & 0x08)) {
            if (o + 3 < n && CONT(1) && CONT(2) && CONT(3)) {
                r = ((c & 0x07) << 18) | ((s[o + 1] & 0x3Fu) << 12) | ((s[o + 2] & 0x3Fu) << 6) | (s[o + 3] & 0x3F);
                if (r >= 0x10000 && r <= 0x10FFFF) { *off = o + 4; return r; }
            }
        }
    }
#undef CONT
    *off = o + 1;
    return 0xFFFD;
}

static size_t utf8_put(uint32_t c, uint8_t *d) {
    if (c < 0x80) { d[0] = (uint8_t)c; return 1; }
    if (c < 0x800) { d[0] = (uint8_t)(0xC0 | c >> 6); d[1] = (uint8_t)(0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) {
        d[0] = (uint8_t)(0xE0 | c >> 12); d[1] = (uint8_t)(0x80 | (c >> 6 & 0x3F)); d[2] = (uint8_t)(0x80 | (c & 0x3F));
        return 3;
    }
    d[0] = (uint8_t)(0xF0 | c >> 18); d[1] = (uint8_t)(0x80 | (c >> 12 & 0x3F));
    d[2] = (uint8_t)(0x80 | (c >> 6 & 0x3F)); d[3] = (uint8_t)(0x80 | (c & 0x3F));
    return 4;
}

/* GPT-2 bytes_to_unicode */
static uint16_t g_b2u[256];
static int16_t  g_u2b[324];

static void init_byte_map(void) {
    int n = 0;
    for (int i = 0; i < 324; i++) g_u2b[i] = -1;
    for (int b = 0; b < 256; b++) {
        bool keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
        g_b2u[b] = (uint16_t)(keep ? b : 256 + n++);
        g_u2b[g_b2u[b]] = (int16_t)b;
    }
}

/* ---------------- hash tables ---------------- */

static uint64_t fnv(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    while (n--) { h ^= (uint8_t)*s++; h *= 1099511628211ULL; }
    return h;
}

static int32_t ht_find(const int32_t *ht, uint32_t mask, const char *blob, const uint32_t *off,
                       const char *s, size_t n) {
    for (uint32_t i = (uint32_t)fnv(s, n) & mask;; i = (i + 1) & mask) {
        int32_t id = ht[i];
        if (id < 0) return -1;
        if (off[id + 1] - off[id] == n && memcmp(blob + off[id], s, n) == 0) return id;
    }
}

/* overwrite: later duplicate wins (llama token_to_id[word] = i); else first wins (bpe_ranks.emplace) */
static int32_t *ht_build(int32_t count, uint32_t *mask, const char *blob, const uint32_t *off, bool overwrite) {
    uint32_t cap = 1;
    while (cap < (uint32_t)count * 2u) cap <<= 1;
    int32_t *ht = malloc(cap * sizeof *ht);
    if (!ht) return NULL;
    memset(ht, 0xFF, cap * sizeof *ht);
    *mask = cap - 1;
    for (int32_t id = 0; id < count; id++) {
        const char *s = blob + off[id];
        size_t n = off[id + 1] - off[id];
        uint32_t i = (uint32_t)fnv(s, n) & *mask;
        for (; ht[i] >= 0; i = (i + 1) & *mask) {
            int32_t o = ht[i];
            if (off[o + 1] - off[o] == n && memcmp(blob + off[o], s, n) == 0) break;
        }
        if (ht[i] < 0 || overwrite) ht[i] = id;
    }
    return ht;
}

static int32_t find_tok(const sc_tok_t *t, const char *s, size_t n) {
    return ht_find(t->tok_ht, t->tok_mask, t->tok_blob, t->tok_off, s, n);
}

/* ---------------- GGUF KV reader ---------------- */

enum { G_STR = 8, G_ARR = 9 };
static const uint8_t g_tsize[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static bool rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
static bool rd_u32(FILE *f, uint32_t *v) { return rd(f, v, 4); }
static bool rd_u64(FILE *f, uint64_t *v) { return rd(f, v, 8); }

static bool skip_val(FILE *f, uint32_t type) {
    uint64_t n;
    if (type == G_STR) return rd_u64(f, &n) && fseek64(f, (long long)n, SEEK_CUR) == 0;
    if (type == G_ARR) {
        uint32_t et;
        if (!rd_u32(f, &et) || !rd_u64(f, &n)) return false;
        if (et == G_STR || et == G_ARR) {
            for (uint64_t i = 0; i < n; i++) if (!skip_val(f, et)) return false;
            return true;
        }
        return et < 13 && fseek64(f, (long long)(n * g_tsize[et]), SEEK_CUR) == 0;
    }
    return type < 13 && fseek64(f, g_tsize[type], SEEK_CUR) == 0;
}

static bool rd_int(FILE *f, uint32_t type, int32_t *v) {
    uint64_t x = 0;
    if (type >= 13 || type == G_STR || type == G_ARR || type == 6 || type == 12) return skip_val(f, type);
    if (!rd(f, &x, g_tsize[type])) return false;
    *v = (int32_t)x;
    return true;
}

static bool rd_str_arr(FILE *f, uint32_t type, int32_t *count, char **blob, uint32_t **off) {
    uint32_t et;
    uint64_t n, len;
    if (type != G_ARR || !rd_u32(f, &et) || et != G_STR || !rd_u64(f, &n) || n >= INT32_MAX) return false;
    size_t cap = (size_t)n * 8 + 64, used = 0;
    *off = malloc((size_t)(n + 1) * sizeof **off);
    *blob = malloc(cap);
    if (!*off || !*blob) return false;
    for (uint64_t i = 0; i < n; i++) {
        if (!rd_u64(f, &len) || len > (1u << 20)) return false;
        if (used + len > cap) {
            while (used + len > cap) cap *= 2;
            char *nb = realloc(*blob, cap);
            if (!nb) return false;
            *blob = nb;
        }
        if (!rd(f, *blob + used, (size_t)len)) return false;
        (*off)[i] = (uint32_t)used;
        used += (size_t)len;
    }
    (*off)[n] = (uint32_t)used;
    *count = (int32_t)n;
    return true;
}

static const sc_tok_t *g_sort_tok;
static int cmp_special(const void *a, const void *b) { /* length desc, then id asc */
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    const uint32_t *off = g_sort_tok->tok_off;
    uint32_t lx = off[x + 1] - off[x], ly = off[y + 1] - off[y];
    return lx != ly ? (lx < ly ? 1 : -1) : (x > y) - (x < y);
}

/* ---------------- HF tokenizer.json loader (zero mmap, buffered fread) ---------------- */

typedef struct {
    const char *s;
    size_t      len;
    size_t      pos;
} jcur_t;

static void j_ws(jcur_t *j) {
    while (j->pos < j->len) {
        char ch = j->s[j->pos];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') j->pos++;
        else break;
    }
}

static bool j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char c = p[i];
        uint32_t d;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10u + (uint32_t)(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + (uint32_t)(c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

static bool j_parse_str(jcur_t *j, char **buf, size_t *cap, size_t *out_len) {
    j_ws(j);
    if (j->pos >= j->len || j->s[j->pos] != '"') return false;
    j->pos++;
    size_t n = 0;
    while (j->pos < j->len) {
        unsigned char c = (unsigned char)j->s[j->pos++];
        if (c == '"') {
            if (out_len) *out_len = n;
            return true;
        }
        uint8_t tmp[4];
        size_t tn = 0;
        if (c == '\\') {
            if (j->pos >= j->len) return false;
            char e = j->s[j->pos++];
            switch (e) {
                case '"':  tmp[0] = '"';  tn = 1; break;
                case '\\': tmp[0] = '\\'; tn = 1; break;
                case '/':  tmp[0] = '/';  tn = 1; break;
                case 'b':  tmp[0] = '\b'; tn = 1; break;
                case 'f':  tmp[0] = '\f'; tn = 1; break;
                case 'n':  tmp[0] = '\n'; tn = 1; break;
                case 'r':  tmp[0] = '\r'; tn = 1; break;
                case 't':  tmp[0] = '\t'; tn = 1; break;
                case 'u': {
                    if (j->pos + 4 > j->len) return false;
                    uint32_t cp = 0;
                    if (!j_hex4(j->s + j->pos, &cp)) return false;
                    j->pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && j->pos + 6 <= j->len &&
                        j->s[j->pos] == '\\' && j->s[j->pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (j_hex4(j->s + j->pos + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            j->pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    tn = utf8_put(cp, tmp);
                    break;
                }
                default: return false;
            }
        } else {
            tmp[0] = c;
            tn = 1;
        }
        if (n + tn + 1 > *cap) {
            size_t nc = (*cap < 256) ? 256 : (*cap * 2);
            while (nc < n + tn + 1) nc *= 2;
            char *nb = realloc(*buf, nc);
            if (!nb) return false;
            *buf = nb;
            *cap = nc;
        }
        memcpy(*buf + n, tmp, tn);
        n += tn;
    }
    return false;
}

static bool j_parse_int(jcur_t *j, int64_t *out) {
    j_ws(j);
    bool neg = false;
    if (j->pos < j->len && j->s[j->pos] == '-') { neg = true; j->pos++; }
    if (j->pos >= j->len || j->s[j->pos] < '0' || j->s[j->pos] > '9') return false;
    int64_t v = 0;
    while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
        v = v * 10 + (j->s[j->pos++] - '0');
    }
    *out = neg ? -v : v;
    return true;
}

static bool j_skip(jcur_t *j) {
    j_ws(j);
    if (j->pos >= j->len) return false;
    char c = j->s[j->pos];
    if (c == '"') {
        j->pos++;
        while (j->pos < j->len) {
            char ch = j->s[j->pos++];
            if (ch == '\\') { if (j->pos >= j->len) return false; j->pos++; }
            else if (ch == '"') return true;
        }
        return false;
    }
    if (c == '{' || c == '[') {
        char close = (c == '{') ? '}' : ']';
        j->pos++;
        j_ws(j);
        if (j->pos < j->len && j->s[j->pos] == close) { j->pos++; return true; }
        for (;;) {
            if (c == '{') {
                if (!j_skip(j)) return false;
                j_ws(j);
                if (j->pos >= j->len || j->s[j->pos++] != ':') return false;
            }
            if (!j_skip(j)) return false;
            j_ws(j);
            if (j->pos >= j->len) return false;
            char sep = j->s[j->pos++];
            if (sep == close) return true;
            if (sep != ',') return false;
        }
    }
    while (j->pos < j->len) {
        char ch = j->s[j->pos];
        if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
        j->pos++;
    }
    return true;
}

typedef struct { char *s; uint32_t len; int32_t id; int32_t ty; } j_tok_item_t;

static int tok_load_json(sc_tok_t *t, FILE *f) {
    fseek64(f, 0, SEEK_END);
    long long fsz = _ftelli64(f);
    fseek64(f, 0, SEEK_SET);
    if (fsz <= 0 || fsz > 128LL * 1024LL * 1024LL) { fclose(f); return -10; }
    char *json = malloc((size_t)fsz + 1);
    if (!json) { fclose(f); return -11; }
    if (fread(json, 1, (size_t)fsz, f) != (size_t)fsz) { free(json); fclose(f); return -12; }
    fclose(f);
    json[fsz] = 0;

    jcur_t j = { json, (size_t)fsz, 0 };
    char *tmp = malloc(1024), *tmp2 = malloc(1024);
    size_t tcap = 1024, tcap2 = 1024;
    j_tok_item_t *items = NULL;
    size_t items_n = 0, items_cap = 0;
    char *mb = malloc(4 * 1024 * 1024);
    uint32_t *mo = malloc(262144 * sizeof(uint32_t));
    size_t mb_cap = 4 * 1024 * 1024, mb_used = 0, mo_cap = 262144;
    int32_t n_merges = 0, max_id = -1;
    int rc = -13;
    if (!tmp || !tmp2 || !mb || !mo) goto fail;

    j_ws(&j);
    if (j.pos >= j.len || j.s[j.pos++] != '{') goto fail;
    for (;;) {
        j_ws(&j);
        if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
        size_t kl = 0;
        if (!j_parse_str(&j, &tmp, &tcap, &kl)) goto fail;
        j_ws(&j);
        if (j.pos >= j.len || j.s[j.pos++] != ':') goto fail;
        if (kl == 12 && memcmp(tmp, "added_tokens", 12) == 0) {
            j_ws(&j);
            if (j.pos >= j.len || j.s[j.pos++] != '[') goto fail;
            j_ws(&j);
            if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; }
            else for (;;) {
                j_ws(&j);
                if (j.pos >= j.len || j.s[j.pos++] != '{') goto fail;
                int32_t aid = -1; bool special = true; char *astr = NULL; size_t alen = 0;
                for (;;) {
                    j_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
                    size_t akl = 0;
                    if (!j_parse_str(&j, &tmp, &tcap, &akl)) goto fail;
                    j_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != ':') goto fail;
                    if (akl == 2 && memcmp(tmp, "id", 2) == 0) {
                        int64_t iv = -1;
                        if (!j_parse_int(&j, &iv)) goto fail;
                        aid = (int32_t)iv;
                    } else if (akl == 7 && memcmp(tmp, "content", 7) == 0) {
                        if (!j_parse_str(&j, &tmp2, &tcap2, &alen)) goto fail;
                        free(astr);
                        astr = malloc(alen + 1);
                        if (!astr) goto fail;
                        memcpy(astr, tmp2, alen); astr[alen] = 0;
                    } else if (akl == 7 && memcmp(tmp, "special", 7) == 0) {
                        j_ws(&j);
                        special = (j.pos < j.len && j.s[j.pos] == 't');
                        if (!j_skip(&j)) goto fail;
                    } else {
                        if (!j_skip(&j)) goto fail;
                    }
                    j_ws(&j);
                    if (j.pos >= j.len) { free(astr); goto fail; }
                    if (j.s[j.pos] == ',') { j.pos++; continue; }
                    if (j.s[j.pos] == '}') { j.pos++; break; }
                    free(astr); goto fail;
                }
                if (aid >= 0 && astr) {
                    if (items_n == items_cap) {
                        size_t nc = items_cap ? items_cap * 2 : 300000;
                        j_tok_item_t *ni = realloc(items, nc * sizeof *ni);
                        if (!ni) { free(astr); goto fail; }
                        items = ni; items_cap = nc;
                    }
                    items[items_n++] = (j_tok_item_t){ astr, (uint32_t)alen, aid, special ? 3 : 4 };
                    if (aid > max_id) max_id = aid;
                } else {
                    free(astr);
                }
                j_ws(&j);
                if (j.pos >= j.len) goto fail;
                if (j.s[j.pos] == ',') { j.pos++; continue; }
                if (j.s[j.pos] == ']') { j.pos++; break; }
                goto fail;
            }
        } else if (kl == 5 && memcmp(tmp, "model", 5) == 0) {
            j_ws(&j);
            if (j.pos >= j.len || j.s[j.pos++] != '{') goto fail;
            for (;;) {
                j_ws(&j);
                if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; break; }
                size_t mkl = 0;
                if (!j_parse_str(&j, &tmp, &tcap, &mkl)) goto fail;
                j_ws(&j);
                if (j.pos >= j.len || j.s[j.pos++] != ':') goto fail;
                if (mkl == 5 && memcmp(tmp, "vocab", 5) == 0) {
                    j_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '{') goto fail;
                    j_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == '}') { j.pos++; }
                    else for (;;) {
                        size_t vl = 0; int64_t vid = -1;
                        if (!j_parse_str(&j, &tmp2, &tcap2, &vl)) goto fail;
                        j_ws(&j);
                        if (j.pos >= j.len || j.s[j.pos++] != ':') goto fail;
                        if (!j_parse_int(&j, &vid) || vid < 0 || vid >= INT32_MAX) goto fail;
                        char *vs = malloc(vl + 1);
                        if (!vs) goto fail;
                        memcpy(vs, tmp2, vl); vs[vl] = 0;
                        if (items_n == items_cap) {
                            size_t nc = items_cap ? items_cap * 2 : 300000;
                            j_tok_item_t *ni = realloc(items, nc * sizeof *ni);
                            if (!ni) { free(vs); goto fail; }
                            items = ni; items_cap = nc;
                        }
                        items[items_n++] = (j_tok_item_t){ vs, (uint32_t)vl, (int32_t)vid, 1 };
                        if ((int32_t)vid > max_id) max_id = (int32_t)vid;
                        j_ws(&j);
                        if (j.pos >= j.len) goto fail;
                        if (j.s[j.pos] == ',') { j.pos++; continue; }
                        if (j.s[j.pos] == '}') { j.pos++; break; }
                        goto fail;
                    }
                } else if (mkl == 6 && memcmp(tmp, "merges", 6) == 0) {
                    j_ws(&j);
                    if (j.pos >= j.len || j.s[j.pos++] != '[') goto fail;
                    j_ws(&j);
                    if (j.pos < j.len && j.s[j.pos] == ']') { j.pos++; }
                    else for (;;) {
                        j_ws(&j);
                        size_t ml = 0;
                        if (j.pos < j.len && j.s[j.pos] == '[') {
                            j.pos++;
                            size_t l1 = 0, l2 = 0;
                            if (!j_parse_str(&j, &tmp, &tcap, &l1)) goto fail;
                            j_ws(&j);
                            if (j.pos >= j.len || j.s[j.pos++] != ',') goto fail;
                            if (!j_parse_str(&j, &tmp2, &tcap2, &l2)) goto fail;
                            j_ws(&j);
                            if (j.pos >= j.len || j.s[j.pos++] != ']') goto fail;
                            ml = l1 + 1 + l2;
                            if (mb_used + ml > mb_cap) {
                                while (mb_used + ml > mb_cap) mb_cap *= 2;
                                char *nb = realloc(mb, mb_cap);
                                if (!nb) goto fail;
                                mb = nb;
                            }
                            if ((size_t)n_merges + 2 > mo_cap) {
                                mo_cap *= 2;
                                uint32_t *no = realloc(mo, mo_cap * sizeof(uint32_t));
                                if (!no) goto fail;
                                mo = no;
                            }
                            mo[n_merges++] = (uint32_t)mb_used;
                            memcpy(mb + mb_used, tmp, l1); mb[mb_used + l1] = ' ';
                            memcpy(mb + mb_used + l1 + 1, tmp2, l2);
                            mb_used += ml;
                        } else {
                            if (!j_parse_str(&j, &tmp2, &tcap2, &ml)) goto fail;
                            if (mb_used + ml > mb_cap) {
                                while (mb_used + ml > mb_cap) mb_cap *= 2;
                                char *nb = realloc(mb, mb_cap);
                                if (!nb) goto fail;
                                mb = nb;
                            }
                            if ((size_t)n_merges + 2 > mo_cap) {
                                mo_cap *= 2;
                                uint32_t *no = realloc(mo, mo_cap * sizeof(uint32_t));
                                if (!no) goto fail;
                                mo = no;
                            }
                            mo[n_merges++] = (uint32_t)mb_used;
                            memcpy(mb + mb_used, tmp2, ml);
                            mb_used += ml;
                        }
                        j_ws(&j);
                        if (j.pos >= j.len) goto fail;
                        if (j.s[j.pos] == ',') { j.pos++; continue; }
                        if (j.s[j.pos] == ']') { j.pos++; break; }
                        goto fail;
                    }
                } else {
                    if (!j_skip(&j)) goto fail;
                }
                j_ws(&j);
                if (j.pos >= j.len) goto fail;
                if (j.s[j.pos] == ',') { j.pos++; continue; }
                if (j.s[j.pos] == '}') { j.pos++; break; }
                goto fail;
            }
        } else {
            if (!j_skip(&j)) goto fail;
        }
        j_ws(&j);
        if (j.pos >= j.len) goto fail;
        if (j.s[j.pos] == ',') { j.pos++; continue; }
        if (j.s[j.pos] == '}') { j.pos++; break; }
        goto fail;
    }

    if (max_id < 0 || n_merges <= 0) goto fail;
    t->n_vocab = max_id + 1;
    t->n_merges = n_merges;
    t->bos_id = 248044;
    t->eos_id = 248046;
    t->pad_id = 248044;
    strcpy(t->pre, "qwen4");
    t->ignore_merges = true;

    size_t blob_cap = 0;
    for (size_t i = 0; i < items_n; ++i) blob_cap += items[i].len;
    t->tok_off = malloc((size_t)(t->n_vocab + 1) * sizeof(uint32_t));
    t->tok_type = malloc((size_t)t->n_vocab * sizeof(int32_t));
    t->tok_blob = malloc(blob_cap + 64);
    if (!t->tok_off || !t->tok_type || !t->tok_blob) goto fail;
    /* Slot pointers by id so added_tokens override vocab entries cleanly */
    const char **slot_s = calloc((size_t)t->n_vocab, sizeof(char *));
    uint32_t *slot_l = calloc((size_t)t->n_vocab, sizeof(uint32_t));
    if (!slot_s || !slot_l) { free(slot_s); free(slot_l); goto fail; }
    for (int32_t i = 0; i < t->n_vocab; ++i) t->tok_type[i] = 5;
    for (size_t i = 0; i < items_n; ++i) {
        int32_t id = items[i].id;
        slot_s[id] = items[i].s;
        slot_l[id] = items[i].len;
        t->tok_type[id] = items[i].ty;
    }
    size_t used = 0;
    for (int32_t i = 0; i < t->n_vocab; ++i) {
        t->tok_off[i] = (uint32_t)used;
        if (slot_s[i] && slot_l[i]) {
            memcpy(t->tok_blob + used, slot_s[i], slot_l[i]);
            used += slot_l[i];
        }
    }
    t->tok_off[t->n_vocab] = (uint32_t)used;
    free(slot_s);
    free(slot_l);
    mo[n_merges] = (uint32_t)mb_used;
    t->mrg_blob = mb; mb = NULL;
    t->mrg_off  = mo; mo = NULL;

    t->tok_ht = ht_build(t->n_vocab, &t->tok_mask, t->tok_blob, t->tok_off, true);
    t->mrg_ht = ht_build(t->n_merges, &t->mrg_mask, t->mrg_blob, t->mrg_off, false);
    t->special = malloc(sizeof(int32_t) * 1024);
    if (!t->tok_ht || !t->mrg_ht || !t->special) goto fail;
    for (int32_t i = 0; i < t->n_vocab; i++) {
        int32_t ty = t->tok_type[i];
        if ((ty == 2 || ty == 3 || ty == 4) && t->n_special < 1024) t->special[t->n_special++] = i;
    }
    g_sort_tok = t;
    qsort(t->special, (size_t)t->n_special, sizeof(int32_t), cmp_special);
    rc = 0;
fail:
    for (size_t i = 0; i < items_n; ++i) free(items[i].s);
    free(items); free(tmp); free(tmp2); free(mb); free(mo); free(json);
    if (rc) sc_tok_free(t);
    return rc;
}

int sc_tok_load(sc_tok_t *t, const char *path) {
    memset(t, 0, sizeof *t);
    t->bos_id = t->eos_id = t->pad_id = -1;
    init_byte_map();
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    setvbuf(f, NULL, _IOFBF, 1 << 20);
    int ch;
    do { ch = fgetc(f); } while (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n');
    if (ch == EOF) { fclose(f); return -2; }
    ungetc(ch, f);
    if (ch == '{') return tok_load_json(t, f);
    char key[256], model[32] = "";
    uint32_t magic, ver, type;
    uint64_t n_tensors, n_kv, klen;
    int32_t n_types = 0, rc = -2;
    if (!rd_u32(f, &magic) || magic != 0x46554747u || !rd_u32(f, &ver) || ver < 2 ||
        !rd_u64(f, &n_tensors) || !rd_u64(f, &n_kv)) goto done;
    for (uint64_t k = 0; k < n_kv; k++) {
        if (!rd_u64(f, &klen) || klen >= sizeof key || !rd(f, key, (size_t)klen) || !rd_u32(f, &type)) goto done;
        key[klen] = 0;
        bool ok;
        if (!strcmp(key, "tokenizer.ggml.tokens")) {
            ok = rd_str_arr(f, type, &t->n_vocab, &t->tok_blob, &t->tok_off);
        } else if (!strcmp(key, "tokenizer.ggml.merges")) {
            ok = rd_str_arr(f, type, &t->n_merges, &t->mrg_blob, &t->mrg_off);
        } else if (!strcmp(key, "tokenizer.ggml.token_type")) {
            uint32_t et;
            uint64_t n = 0;
            ok = type == G_ARR && rd_u32(f, &et) && et == 5 && rd_u64(f, &n) && n < INT32_MAX;
            if (ok) {
                t->tok_type = malloc((size_t)n * 4);
                ok = t->tok_type && rd(f, t->tok_type, (size_t)n * 4);
                n_types = (int32_t)n;
            }
        } else if (!strcmp(key, "tokenizer.ggml.pre") || !strcmp(key, "tokenizer.ggml.model")) {
            char *dst = key[15] == 'p' ? t->pre : model;
            uint64_t n = 0;
            ok = type == G_STR && rd_u64(f, &n) && n < 32 && rd(f, dst, (size_t)n);
            if (ok) dst[n] = 0;
        } else if (!strcmp(key, "tokenizer.ggml.bos_token_id")) {
            ok = rd_int(f, type, &t->bos_id);
        } else if (!strcmp(key, "tokenizer.ggml.eos_token_id")) {
            ok = rd_int(f, type, &t->eos_id);
        } else if (!strcmp(key, "tokenizer.ggml.padding_token_id")) {
            ok = rd_int(f, type, &t->pad_id);
        } else {
            ok = skip_val(f, type);
        }
        if (!ok) goto done;
    }
    rc = -3;
    if (strcmp(model, "gpt2") || !t->n_vocab || !t->n_merges || n_types != t->n_vocab) goto done;
    rc = -4;
    if (strcmp(t->pre, "qwen4") && strcmp(t->pre, "qwen35")) goto done; /* only the qwen35 split is implemented */
    t->ignore_merges = !strcmp(t->pre, "qwen4");
    rc = -5;
    t->tok_ht = ht_build(t->n_vocab, &t->tok_mask, t->tok_blob, t->tok_off, true);
    t->mrg_ht = ht_build(t->n_merges, &t->mrg_mask, t->mrg_blob, t->mrg_off, false);
    t->special = malloc(sizeof(int32_t) * 1024);
    if (!t->tok_ht || !t->mrg_ht || !t->special) goto done;
    for (int32_t i = 0; i < t->n_vocab; i++) {
        int32_t ty = t->tok_type[i];
        if ((ty == 2 || ty == 3 || ty == 4) && t->n_special < 1024) t->special[t->n_special++] = i;
    }
    g_sort_tok = t;
    qsort(t->special, (size_t)t->n_special, sizeof(int32_t), cmp_special);
    rc = 0;
done:
    fclose(f);
    if (rc) sc_tok_free(t);
    return rc;
}

void sc_tok_free(sc_tok_t *t) {
    free(t->tok_blob); free(t->tok_off); free(t->tok_type);
    free(t->mrg_blob); free(t->mrg_off);
    free(t->tok_ht); free(t->mrg_ht); free(t->special);
    memset(t, 0, sizeof *t);
}

/* ---------------- encode ---------------- */

typedef struct { int32_t *ids; size_t max, n; } out_t;
static void emit(out_t *o, int32_t id) { if (o->n < o->max) o->ids[o->n] = id; o->n++; }

typedef struct { int32_t rank, left, right, size; } bigram_t;
typedef struct { uint32_t off, n; int32_t prev, next; } sym_t;

typedef struct {
    const sc_tok_t *t;
    out_t *out;
    sym_t *sym;
    bigram_t *heap;
    size_t heap_n;
    char *key;  /* scratch "left right" */
} bpe_t;

static bool bg_less(const bigram_t *a, const bigram_t *b) {
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static void heap_push(bpe_t *b, bigram_t g) {
    size_t i = b->heap_n++;
    while (i && bg_less(&g, &b->heap[(i - 1) / 2])) { b->heap[i] = b->heap[(i - 1) / 2]; i = (i - 1) / 2; }
    b->heap[i] = g;
}

static bigram_t heap_pop(bpe_t *b) {
    bigram_t top = b->heap[0], last = b->heap[--b->heap_n];
    size_t i = 0, n = b->heap_n;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && bg_less(&b->heap[c + 1], &b->heap[c])) c++;
        if (!bg_less(&b->heap[c], &last)) break;
        b->heap[i] = b->heap[c];
        i = c;
    }
    if (n) b->heap[i] = last;
    return top;
}

static void add_bigram(bpe_t *b, const char *w, int32_t l, int32_t r) {
    if (l < 0 || r < 0) return;
    const sym_t *L = &b->sym[l], *R = &b->sym[r];
    memcpy(b->key, w + L->off, L->n);
    b->key[L->n] = ' ';
    memcpy(b->key + L->n + 1, w + R->off, R->n);
    const sc_tok_t *t = b->t;
    int32_t rank = ht_find(t->mrg_ht, t->mrg_mask, t->mrg_blob, t->mrg_off, b->key, L->n + 1 + R->n);
    if (rank >= 0) heap_push(b, (bigram_t){rank, l, r, (int32_t)(L->n + R->n)});
}

static void bpe_word(bpe_t *b, const char *w, size_t wn) {
    static const uint8_t len_lut[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    const sc_tok_t *t = b->t;
    int32_t id = t->ignore_merges ? find_tok(t, w, wn) : -1;
    if (id >= 0) { emit(b->out, id); return; }
    int32_t ns = 0;
    for (size_t off = 0; off < wn; ns++) {
        size_t cl = len_lut[(uint8_t)w[off] >> 4];
        if (cl > wn - off) cl = wn - off;
        b->sym[ns] = (sym_t){(uint32_t)off, (uint32_t)cl, ns - 1, off + cl == wn ? -1 : ns + 1};
        off += cl;
    }
    b->heap_n = 0;
    for (int32_t i = 1; i < ns; i++) add_bigram(b, w, i - 1, i);
    while (b->heap_n) {
        bigram_t g = heap_pop(b);
        sym_t *L = &b->sym[g.left], *R = &b->sym[g.right];
        if (!L->n || !R->n || (int32_t)(L->n + R->n) != g.size) continue;
        L->n += R->n;
        R->n = 0;
        L->next = R->next;
        if (R->next >= 0) b->sym[R->next].prev = g.left;
        add_bigram(b, w, L->prev, g.left);
        add_bigram(b, w, g.left, L->next);
    }
    for (int32_t i = 0; i < ns; i++) {
        const sym_t *s = &b->sym[i];
        if (!s->n) continue;
        id = find_tok(t, w + s->off, s->n);
        if (id >= 0) { emit(b->out, id); continue; }
        for (uint32_t j = 0; j < s->n; j++) {
            int32_t bid = find_tok(t, w + s->off + j, 1);
            if (bid >= 0) emit(b->out, bid);
        }
    }
}

/* Raw fragment: llama.cpp unicode_regex_split_custom_qwen35 + byte encoding + BPE per word. */
static int encode_raw(const sc_tok_t *t, const uint8_t *s, size_t n, out_t *out) {
    uint32_t *cp = malloc(n * sizeof *cp);
    uint8_t *fl = malloc(n);
    char *w = malloc(n * 8 + 8);            /* byte-encoded word: <= 4 bytes/cpt * 2 bytes/byte */
    char *key = malloc(n * 8 + 8);
    sym_t *sym = malloc(n * 8 * sizeof *sym + sizeof *sym);
    bigram_t *heap = malloc(n * 8 * 3 * sizeof *heap + sizeof *heap);
    int rc = -1;
    if (!cp || !fl || !w || !key || !sym || !heap) goto done;
    size_t nc = 0;
    for (size_t o = 0; o < n;) { cp[nc] = utf8_next(s, n, &o); fl[nc] = cpt_flags(cp[nc]); nc++; }
    bpe_t b = {t, out, sym, heap, 0, key};

#define FL(p) ((p) < nc ? fl[p] : 0)
#define CP(p) ((p) < nc ? cp[p] : 0xFFFFFFFFu)
#define LOW(c) ((c) >= 'A' && (c) <= 'Z' ? (c) + 32 : (c))
    size_t pos = 0, prev = 0;
    while (pos < nc) {
        uint32_t c = cp[pos];
        uint8_t f = fl[pos];
        size_t end = pos + 1; /* default: no match -> single cpt */
        if (c == '\'' && pos + 1 < nc) {
            uint32_t c1 = LOW(cp[pos + 1]), c2 = pos + 2 < nc ? LOW(cp[pos + 2]) : 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { end = pos + 2; goto word; }
            if (pos + 2 < nc && ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l'))) {
                end = pos + 3; goto word;
            }
        }
        if (!(c == '\r' || c == '\n' || (f & F_N))) {
            if ((f & (F_L | F_M)) || (FL(pos + 1) & (F_L | F_M))) {
                end = pos + 1;
                while (FL(end) & (F_L | F_M)) end++;
                goto word;
            }
        }
        if (f & F_N) { end = pos + 1; goto word; }
        {
            uint8_t f2 = c == ' ' ? FL(pos + 1) : f;
            if (!(f2 & (F_WS | F_L | F_M | F_N)) && f) {
                end = pos + (c == ' ');
                while (!(f2 & (F_WS | F_L | F_M | F_N)) && f2) { end++; f2 = FL(end); }
                while (CP(end) == '\r' || CP(end) == '\n') end++;
                goto word;
            }
            size_t nws = 0, last_rn = 0;
            while (FL(pos + nws) & F_WS) {
                uint32_t c2 = cp[pos + nws];
                if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
                nws++;
            }
            if (last_rn) end = last_rn;
            else if (nws > 1 && pos + nws < nc) end = pos + nws - 1;
            else if (nws) end = pos + nws;
        }
    word:
        if (end > prev) {
            size_t wn = 0;
            for (size_t i = prev; i < end; i++) {
                uint8_t u[4];
                size_t k = utf8_put(cp[i], u);
                for (size_t j = 0; j < k; j++) wn += utf8_put(g_b2u[u[j]], (uint8_t *)w + wn);
            }
            bpe_word(&b, w, wn);
        }
        prev = pos = end;
    }
#undef FL
#undef CP
#undef LOW
    rc = 0;
done:
    free(cp); free(fl); free(w); free(key); free(sym); free(heap);
    return rc;
}

typedef struct { int32_t id; size_t off, len; } frag_t; /* id < 0: raw text */

int sc_tok_encode(const sc_tok_t *t, const char *text, size_t len, int32_t *out_ids, size_t max_ids,
                  bool parse_special) {
    out_t out = {out_ids, max_ids, 0};
    if (!len) return 0;
    /* each special match adds <= 2 fragments; matches are >= 1 byte => <= 2*len+1 fragments */
    size_t cap = 2 * len + 2, nf = 1;
    frag_t *fr = malloc(cap * sizeof *fr), *nx = malloc(cap * sizeof *nx);
    int rc = -1;
    if (!fr || !nx) goto done;
    fr[0] = (frag_t){-1, 0, len};
    /* llama.cpp tokenizer_st_partition: for each special (longest first), split every raw fragment */
    for (int32_t si = 0; si < t->n_special; si++) {
        int32_t id = t->special[si];
        if (!parse_special && t->tok_type[id] != 4) continue;
        const char *sp = t->tok_blob + t->tok_off[id];
        size_t sl = t->tok_off[id + 1] - t->tok_off[id], nn = 0;
        if (!sl) continue;
        for (size_t i = 0; i < nf; i++) {
            if (fr[i].id >= 0 || fr[i].len < sl) { nx[nn++] = fr[i]; continue; }
            size_t o = fr[i].off, e = fr[i].off + fr[i].len, p = o;
            while (p + sl <= e) {
                const char *m = memchr(text + p, sp[0], e - sl + 1 - p);
                if (!m) break;
                p = (size_t)(m - text);
                if (memcmp(m, sp, sl)) { p++; continue; }
                if (p > o) nx[nn++] = (frag_t){-1, o, p - o};
                nx[nn++] = (frag_t){id, p, sl};
                o = p = p + sl;
            }
            if (o < e) nx[nn++] = (frag_t){-1, o, e - o};
        }
        frag_t *tmp = fr; fr = nx; nx = tmp; nf = nn;
    }
    for (size_t i = 0; i < nf; i++) {
        if (fr[i].id >= 0) emit(&out, fr[i].id);
        else if (encode_raw(t, (const uint8_t *)text + fr[i].off, fr[i].len, &out)) goto done;
    }
    rc = out.n > max_ids ? -(int)out.n : (int)out.n;
done:
    free(fr); free(nx);
    return rc;
}

/* ---------------- decode ---------------- */

int sc_tok_decode(const sc_tok_t *t, const int32_t *ids, size_t n_ids, char *buf, size_t max) {
    size_t n = 0;
#define PUT(ch) do { if (n < max) buf[n] = (char)(ch); n++; } while (0)
    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || id >= t->n_vocab) return INT32_MIN;
        const uint8_t *s = (const uint8_t *)t->tok_blob + t->tok_off[id];
        size_t sl = t->tok_off[id + 1] - t->tok_off[id];
        int32_t ty = t->tok_type[id];
        if (ty == 2 || ty == 3 || ty == 4) {
            for (size_t j = 0; j < sl; j++) PUT(s[j]);
        } else if (ty == 1) {
            for (size_t o = 0; o < sl;) {
                size_t o0 = o;
                uint32_t c = utf8_next(s, sl, &o);
                if (c < 324 && g_u2b[c] >= 0) PUT(g_u2b[c]);
                else for (; o0 < o; o0++) PUT(s[o0]);
            }
        }
    }
#undef PUT
    if (n < max) buf[n] = 0;
    return n > max ? -(int)n : (int)n;
}
