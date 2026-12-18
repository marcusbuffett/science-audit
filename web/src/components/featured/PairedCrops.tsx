import { useId } from 'react'
import type { ImageCompareData, ImageCompareAlign } from '../ImageComparator'

export const pairedCropsCatalog: Record<number, string> = {
  3945: 'PMC1892035',
  4070: 'PMC2249593',
  3857: 'PMC8476597',
  4014: 'PMC10638610',
  4015: 'PMC9530618',
  3980: 'PMC2249593',
  3999: 'PMC9830434',
  3969: 'PMC6393543',
  3963: 'PMC6405932',
  4000: 'PMC5833790',
  3901: 'PMC5948206',
  3900: 'PMC5948206',
  3998: 'PMC8209273',
  3997: 'PMC8209273',
  3996: 'PMC8209273',
  3968: 'PMC10778290',
  3777: 'PMC7732843',
  3778: 'PMC6441020',
  3779: 'PMC6794326',
  4051: 'PMC5118546',
  3323: 'PMC4860133',
  3342: 'PMC6568171',
  3382: 'PMC5862886',
  2191: 'PMC5405470',
  3272: 'PMC5803194',
  3226: 'PMC5871851',
  1147: 'PMC5504657',
  2944: 'PMC7381747',
  3355: 'PMC4159424',
  3897: 'PMC5852001',
  3812: 'PMC7790819',
  3811: 'PMC7790819',
  3898: 'PMC6433912',
  3946: 'PMC6217061',
  3899: 'PMC4632307',
  3949: 'PMC6115437',
  3948: 'PMC6115437',
  3947: 'PMC6115437',
  3964: 'PMC6956817',
  3967: 'PMC3879186',
  3966: 'PMC5833726',
  4034: 'PMC11994402',
  3984: 'PMC5520712',
  3902: 'PMC5948206',
  4035: 'PMC12375214',
  4764: 'PMC10696058',
  8683: 'PMC11039765',
  4903: 'PMC2193540',
  4943: 'PMC4354030',
  8739: 'PMC6600635',
  8871: 'PMC4335710',
  8881: 'PMC6086839',
  5268: 'PMC10589970',
  9055: 'PMC7543092',
  9054: 'PMC8280107',
  7224: 'PMC6434841',
  7216: 'PMC5567631',
  7504: 'PMC4694886',
  7230: 'PMC4694886',
  7547: 'PMC6117363',
  9077: 'PMC7399486',
  8936: 'PMC4891133',
  8603: 'PMC7072626',
  8923: 'PMC5626684',
  8908: 'PMC7140129',
  5057: 'PMC4694850',
  4738: 'PMC4130162',
  6008: 'PMC4745744',
  6563: 'PMC5226580',
  4776: 'PMC8927409',
  5062: 'PMC8609020',
  9142: 'PMC11837638',
  4719: 'PMC12068296',
  5267: 'PMC5833797',
  8780: 'PMC8866405',
  8990: 'PMC6606035',
  8969: 'PMC8289871',
  6562: 'PMC4351301',
  9005: 'PMC5570191',
  8999: 'PMC6684604',
  4857: 'PMC11541701',
  4993: 'PMC6934498',
  8782: 'PMC4053448',
  4723: 'PMC5723281',
  8988: 'PMC6389901',
  7317: 'PMC8890522',
  5056: 'PMC3988141',
  9000: 'PMC10328497',
  9002: 'PMC8826493',
  8781: 'PMC4663743',
  9038: 'PMC8789897',
  8907: 'PMC5817099',
  4855: 'PMC9072352',
  9034: 'PMC8432334',
  4714: 'PMC7271128',
  4717: 'PMC9876556',
  9003: 'PMC7303144',
  9042: 'PMC10313691',
  4775: 'PMC9758944',
  8917: 'PMC6449261',
  4920: 'PMC5945650',
  8916: 'PMC5680172',
  8909: 'PMC8840105',
  5049: 'PMC7567143',
  4907: 'PMC3763456',
  5114: 'PMC5665976',
  9088: 'PMC10175245',
  8922: 'PMC7953660',
  4770: 'PMC3646720',
  9098: 'PMC7490397',
  9097: 'PMC8514558',
  4783: 'PMC10724275',
  5115: 'PMC8160357',
  8929: 'PMC4974756',
  8924: 'PMC5190026',
  4902: 'PMC5864884',
  9191: 'PMC8581419',
  8930: 'PMC4222936',
  9109: 'PMC5906659',
  8931: 'PMC5593885',
  5051: 'PMC9027425',
  6010: 'PMC6688135',
  9129: 'PMC10899644',
  9108: 'PMC10769826',
  9210: 'PMC9851616',
  8941: 'PMC5029739',
  4769: 'PMC12316029',
  9122: 'PMC8358870',
  9143: 'PMC11310507',
  4743: 'PMC10945611',
  9128: 'PMC12306970',
  9276: 'PMC13091457',
  9247: 'PMC12510662',
  9234: 'PMC12866173',
  9199: 'PMC11452633',
  9292: 'PMC7619200',
  9236: 'PMC12783599',
  9280: 'PMC13076893',
  4827: 'PMC11885453',
  8677: 'PMC3437663',
  8726: 'PMC6275156',
  8680: 'PMC3135342',
  8721: 'PMC6071523',
  8702: 'PMC2987729',
  8684: 'PMC3329891',
  7556: 'PMC6441201',
  8681: 'PMC9762951',
  8714: 'PMC5593860',
  8678: 'PMC5810912',
  8705: 'PMC7898783',
  8712: 'PMC8280141',
  7537: 'PMC4611729',
  5179: 'PMC4990999',
  6567: 'PMC3548815',
  7220: 'PMC6323742',
  7512: 'PMC6581431',
  7514: 'PMC5215453',
  8679: 'PMC6063938',
  4996: 'PMC4629155',
  7222: 'PMC6282329',
  7515: 'PMC4436515',
  7370: 'PMC6484400',
  8825: 'PMC7577012',
  5052: 'PMC4694850',
  5175: 'PMC4868734',
  6568: 'PMC5907316',
  7307: 'PMC6572851',
  7575: 'PMC4256231',
  7578: 'PMC8539551',
  7580: 'PMC9153929',
  7584: 'PMC9532560',
  7524: 'PMC7052272',
  7214: 'PMC8563982',
  7368: 'PMC6484700',
  7215: 'PMC6408539',
  6555: 'PMC6560101',
  7380: 'PMC6507024',
  7445: 'PMC4546293',
  8713: 'PMC8865931',
  4767: 'PMC6294552',
  4856: 'PMC5816015',
  7364: 'PMC5567631',
  7492: 'PMC2953521',
  7513: 'PMC7317234',
  7523: 'PMC4838862',
  7574: 'PMC8543810',
  8742: 'PMC7854523',
  7652: 'PMC7990929',
  7708: 'PMC4362906',
  6558: 'PMC4678692',
  8740: 'PMC2193452',
  7223: 'PMC4831288',
  8751: 'PMC5899436',
  8754: 'PMC2271002',
  7229: 'PMC6364402',
  7581: 'PMC4309257',
  7381: 'PMC5464903',
  4829: 'PMC4410277',
  5194: 'PMC5344207',
  6556: 'PMC3543346',
  7218: 'PMC5221653',
  8765: 'PMC5321292',
  8805: 'PMC4526116',
  8808: 'PMC4291526',
  8841: 'PMC6179362',
  6559: 'PMC5109678',
  4768: 'PMC4956409',
  8762: 'PMC6050487',
  8706: 'PMC8558150',
  8851: 'PMC11499262',
  7583: 'PMC6838365',
  4974: 'PMC6393705',
  6566: 'PMC5438669',
  6570: 'PMC5547974',
  4861: 'PMC7264151',
  7213: 'PMC8492724',
  5176: 'PMC4982598',
  7231: 'PMC5050489',
  8850: 'PMC4977156',
  8764: 'PMC7951180',
  8768: 'PMC6165373',
  7225: 'PMC5464903',
  8804: 'PMC9094669',
  8738: 'PMC3763430',
  6565: 'PMC10578010',
  8806: 'PMC5187440',
  7579: 'PMC9550856',
  7491: 'PMC5584201',
  7232: 'PMC5900716',
  8970: 'PMC10781619',
  8766: 'PMC7102294',
  8998: 'PMC9875052',
  8873: 'PMC6279977',
  7217: 'PMC6242835',
  8878: 'PMC4917962',
  8767: 'PMC6606561',
  6557: 'PMC6390025',
  8872: 'PMC5159542',
  8763: 'PMC5022899',
  7227: 'PMC5482648',
  8879: 'PMC10954206',
  8849: 'PMC7572432',
  6569: 'PMC5589578',
  5054: 'PMC4354737',
  8989: 'PMC8166856',
  8987: 'PMC6080913',
  8971: 'PMC8501112',
  7536: 'PMC6698481',
  7221: 'PMC6408831',
  5053: 'PMC6360067',
  5177: 'PMC4791270',
  8880: 'PMC11016096',
  5116: 'PMC7511874',
  4781: 'PMC5466421',
  4851: 'PMC10336097',
  5103: 'PMC4887888',
  7219: 'PMC5008391',
  7535: 'PMC6155157',
  9016: 'PMC10185470',
  9017: 'PMC4974055',
  9032: 'PMC10834256',
  9007: 'PMC9232104',
  8891: 'PMC5771083',
  9014: 'PMC3627585',
  9015: 'PMC10590755',
  8892: 'PMC12319119',
  9013: 'PMC9573865',
  9006: 'PMC8144412',
  8997: 'PMC3479180',
  4995: 'PMC8498862',
  9071: 'PMC7449699',
  9037: 'PMC7579737',
  8934: 'PMC10436431',
  9035: 'PMC6484011',
  4952: 'PMC9475464',
  7228: 'PMC4683943',
  7382: 'PMC4683943',
  9057: 'PMC8986111',
  9030: 'PMC7442791',
  9082: 'PMC9033827',
  9058: 'PMC5312553',
  8933: 'PMC7691747',
  4862: 'PMC6327029',
  4782: 'PMC5133990',
  9040: 'PMC9519149',
  9004: 'PMC7778601',
  8919: 'PMC6942045',
  8918: 'PMC5354915',
  8889: 'PMC6204188',
  8707: 'PMC8636679',
  5048: 'PMC10946446',
  9080: 'PMC8220246',
  9075: 'PMC7927433',
  9074: 'PMC8253743',
  9072: 'PMC9843063',
  9106: 'PMC9883520',
  9094: 'PMC8143795',
  9091: 'PMC9131281',
  9078: 'PMC8282281',
  9056: 'PMC5386375',
  7226: 'PMC9308187',
  9085: 'PMC7914351',
  9083: 'PMC9822915',
  4836: 'PMC9241051',
  9119: 'PMC9036621',
  8932: 'PMC9516151',
  9089: 'PMC8728585',
  9079: 'PMC9337765',
  9099: 'PMC9741599',
  9090: 'PMC8776794',
  4994: 'PMC11076470',
  8910: 'PMC5591538',
  4942: 'PMC10940088',
  8925: 'PMC5879952',
  8943: 'PMC11733277',
  8911: 'PMC6815399',
  9211: 'PMC5701260',
  5055: 'PMC6699373',
  4859: 'PMC9202026',
  4722: 'PMC6013470',
  9223: 'PMC6231328',
  9092: 'PMC9898507',
  8940: 'PMC9640721',
  8935: 'PMC7008299',
  9179: 'PMC12873177',
  6561: 'PMC10795335',
  5104: 'PMC7605632',
  4951: 'PMC9547976',
  8944: 'PMC8824885',
  5196: 'PMC4232381',
  9198: 'PMC10842026',
  9127: 'PMC12819142',
  9110: 'PMC9084533',
  9093: 'PMC6944701',
  8942: 'PMC7950246',
  8939: 'PMC9391381',
  8937: 'PMC7695400',
  4718: 'PMC10684152',
  9193: 'PMC10515152',
  8978: 'PMC8446370',
  8968: 'PMC11099055',
  9124: 'PMC12316035',
  9112: 'PMC8370772',
  8977: 'PMC11004445',
  9293: 'PMC9800732',
  9209: 'PMC9249761',
  9197: 'PMC9636173',
  9176: 'PMC11978851',
  8966: 'PMC11686104',
  5113: 'PMC3936847',
  4860: 'PMC12446673',
  9294: 'PMC7163445',
  9174: 'PMC12700806',
  8967: 'PMC9628220',
  5178: 'PMC10122426',
  4927: 'PMC11905124',
  9182: 'PMC11737869',
  9151: 'PMC12339706',
  9144: 'PMC10794468',
  9125: 'PMC7579714',
  9175: 'PMC11586777',
  7777: 'PMC5840553',
  9222: 'PMC5833796',
  9145: 'PMC8602950',
  9146: 'PMC8576735',
  5063: 'PMC5650421',
  4969: 'PMC11897329',
  9200: 'PMC11910536',
  9181: 'PMC12180317',
  9253: 'PMC12750793',
  9244: 'PMC12239963',
  9201: 'PMC10870039',
  9126: 'PMC6393883',
  9254: 'PMC12040319',
  9275: 'PMC13195047',
  9256: 'PMC12858066',
  9246: 'PMC12711200',
  9304: 'PMC13475690',
  9281: 'PMC13066034',
  6564: 'PMC11281261',
  4858: 'PMC6347606',
  8890: 'PMC8558327',
  5259: 'PMC4941345',
  9245: 'PMC12749109',
  9282: 'PMC12597101',
  9255: 'PMC10341994',
  9235: 'PMC12805002',
  9178: 'PMC12945389',
  9177: 'PMC10942606',
  4930: 'PMC13099659',
  9305: 'PMC12736790',
  9289: 'PMC13229278',
  9120: 'PMC5472494',
}

// The two sources are the same unannotated crops shown on the detail page.
// Only fade between views that have already been aligned for comparison.
const pairs: Record<number, [string, string, boolean]> = {
  3945: ['2 · Benign (BPH)', '2 · Cancer (PCA)', true],
  4070: ['7A · uPA control', '7A · uPA TRAIL', false],
  3857: ['3J · Cre−, sham', '4C · Cre+, ADR', false],
  4014: ['3a · WT, AA', '4a · AA/Lip-1', false],
  4015: ['9B · Human DD', '6B · Mouse Nox4TG618', false],
  3980: ['1B · Curcumin', '2 · Curcumin + TRAIL', false],
  3999: ['3D · Control', '5A · NT + PCSK9i', false],
  3969: ['2b · A172 DMSO', '6e · A172 AF38+SB21', false],
  3963: ['1C · 0 Gy', '1C · 6 Gy', false],
  4000: ['5a · Sham KO', '5a · Sham WT + DMSO', false],
  3901: ['3c · SGC7901 migration', '6d · MKN45 invasion', true],
  3900: ['2c · PTBP3', '3c · Vector control', true],
  3998: ['9C · Wild type', '3D · Nlrp3−/− + ADA', false],
  3997: ['8B · ADA + SCRsh', '5G · Wild type + ADA', false],
  3996: ['8B · ADA + SCRsh', '1H · STZ + ADA', false],
  3968: ['2E(ii) · HGC27–ESM1', '5G · AGS', true],
  3777: ['2c · Liproxstatin-1', '3d · Clophosome', true],
  3778: ['3f · Vehicle', '4f · Aging control', true],
  3779: ['1b · With TLR7', '6c · Without TLR7', false],
  4051: ['5a · ITA', '7a · EPA', false],
  3323: ['4b · Three months', '5b · Five weeks', true],
  3342: ['2K · M2-EXO', '5E · miR-cn EXO', true],
  3382: ['2c · 20 ms', '3a · 5 ms', true],
  2191: ['Control', 'Treatment', true],
  3272: ['2k · Week 15', '4g · Week 9', false],
  3226: ['2d · Recovery', '3g · Control', true],
  1147: ['Block miR-210-3p', 'Raise miR-141-3p', true],
  2944: ['Pancreatic cells', 'Breast cells', true],
  3355: ['1f · Three months', '4c · Six months', false],
  3897: ['2d · miR-NC', '6c · miR-30a-5p + E2F7', false],
  3812: ['4C · Snai1 shRNA', '6A · p53 shRNA', true],
  3811: ['4C · UUO + vector', '6A · UUO + p53 plasmid', true],
  3898: ['5b · si-HIF-1α', '6a · si-TUG1', true],
  3946: ['1B · shRNA-V', '2F · Bevacizumab', false],
  3899: ['2c · CTSD+/−', '5h · SV2 CTSD+/−', true],
  3949: ['3a · Rabbit NC', '3a · Rabbit ATG7', false],
  3948: ['1d · Human sinus', '3a · Rabbit NC', false],
  3947: ['1d · Human AF', '3a · Rabbit control', false],
  3964: ['2B · DMSO / PBDE-47', '4B · Ad-Fis1 / PBDE-47', false],
  3967: ['1C · High CD98hc', '4C · silCD98hc', false],
  3966: ['3b · Lv-NC control', '6b · miR-455-3p mimic', false],
  4034: ['6H · CLP', '10F · CLP + PD', false],
  3984: ['2c · SW480', '5b · SW620', false],
  3902: ['3c · SGC7901 invasion', '6d · SGC7901 migration', true],
  4035: ['1C · IR 48 h', '7F · IR 6 h + DFO', false],
  4764: ['4a · FAD2', '8a · SAD', false],
  8683: ['4e · NT / ROS', '4e · Exo-Gel / SOD', false],
  4903: ['3C · GATA-2', '4D · GATA-1', false],
  4943: ['8a · K PBS', '7c · Gd@C82(OH)22', false],
  8739: ['2C · 2 h', '2C · 4 h', false],
  8871: ['2a · Melan-a', '2a · SMP3', true],
  8881: ['2d · P40 wild-type', '3c · P120 Elp6-HA', false],
  5268: ['2B · Lung TRIM28', '6B · Liver RNF2', false],
  9055: ['4F · RAW 264.7', 'S2C · Cx3cr1+/+', false],
  9054: ['1B · Ctrl', '1B · F-cKO', false],
  7224: ['2d · EV invasion', '2e · MCUR1 mig.', false],
  7216: ['2D · H1975', '4F · H1975', false],
  7504: ['3g · +B+MMP13i', '5e · TCCSUP alone', false],
  7230: ['3g · TCCSUP+B', '5e · +rhIL-8', false],
  7547: ['4D · Ki-67 (2018)', '4D · PEG10 (2020)', false],
  9077: ['1C · HA-RhoA', '4C · HA-GEF-H1', false],
  8936: ['1B · SW1736 Inv.', '4D · KAT-18 Mig.', false],
  8603: ['1B · shWRNIP1', '10A · WS GFP-RNH1', false],
  8923: ['2C · ATR-Dimer', '3D · CLL + AP205', false],
  8908: ['2d · ACHN NC', '3d · si-lncRNA', false],
  5057: ['3C · SK-MES-1', '3B · H1299 (2016)', false],
  4738: ['4A · dZIP13-RNAi', '4S1C · Control', false],
  6008: ['9A · LV-miR-497', '5B · LV-miR-NC', false],
  6563: ['3G · MCF7', '3G · MDA-MB-231', false],
  4776: ['1e · Adult cKO', '4b · Day 14 cKO', false],
  5062: ['2A · Arl4c-CM', '4L · +siYap+CTGF', false],
  9142: ['1C · 14D untreat.', '7B · PECE+APL', false],
  4719: ['3A · CPBP in vitro', '4C · PBS lung', false],
  5267: ['5d · WNT5A Inv.', '5c · MTSS1 Inv.', true],
  8780: ['2p · Het+HFD', '8h · AAV8-shK2', false],
  8990: ['1S15 · B6 SFTPC', '1S19 · FVB CCSP', false],
  8969: ['3i · Caerulein', '4i · POA', true],
  6562: ['8A · LN18 siRNA', '8B · LN229 + OSM', true],
  9005: ['7S4C · Tex19.1+/+', '7S4C · Tex19.1−/−', false],
  8999: ['2d · RQ/+ oxid.', '5g · RQ/+ TUNEL', false],
  4857: ['2D-d · 60 d', '5F · BO-ET 120 d', false],
  4993: ['4B · CC', '4B · BM', false],
  8782: ['1B · O14+A7', '3B · E2 10⁻⁷ M', false],
  4723: ['5B · WT, injured', '7E · PNU, injured', false],
  8988: ['4A · 125 ng/ml', '6B · AS / Control', false],
  7317: ['5 · Pos. control', '9 · PTX (other)', true],
  5056: ['3C · Mig. mock 2', '5C · Inv. SH3GL2', false],
  9000: ['1C · Skin surface', '1C · Hair follicle', false],
  9002: ['5E · Rapamycin', '6D · Afatinib', false],
  8781: ['1a · LXA4', '3a · NAC', false],
  9038: ['3a · FblΔ/+', '3a · DKO', false],
  8907: ['9A · CD4', '11 · CD31', false],
  4855: ['7G · 320e-Inh', '8G · EFS', false],
  9034: ['1I · Teri WT', '7C · Veh CKO', false],
  4714: ['2a · α4β2-HA', '3h · α4W156A', false],
  4717: ['3A · Dynamic', '6A · Static+RN', false],
  9003: ['2E · AMC-HN-8', '6E · Hep2 Ctrl', true],
  9042: ['2D · ZsGreen−', '3I · ZsGreen+', false],
  4775: ['2F · PBS', '4I · Mimic-NC', false],
  8917: ['2a · β-catenin', '3a · E-cadherin', false],
  4920: ['1c · D7 DNMT3A', '5e · D28 Akt', false],
  8916: ['5C · IR', '5C · PSS(50)+IR', true],
  8909: ['5A · CD68 Bet.', '6A · MCP-1 Ctrl', false],
  5049: ['1B · miR-329', '1B · miR-487b', true],
  4907: ['1h · Day 5 N2', '3a · 4.3 μM', true],
  5114: ['2D · PCE normal', '2D · PCE high-fat', false],
  9088: ['1d · Ctrl D60 RFP', '5f · Ctrl D20 RFP', false],
  8922: ['4d · C8-B4', '7b · C8-D1A', true],
  4770: ['1L · ey>mir-7', '2C · ey>ihog-IR', false],
  9098: ['2G · DSS+MA', '7G · +GW9662+CsA', false],
  9097: ['1H · Saline GP36', '4C · Saline GP36', false],
  4783: ['4g · RD shSKP2.2', '5e · RD siSKP2', false],
  5115: ['8B · Col 0 Tun', '8B · NAC085 PEG', false],
  8929: ['2C · FOXA2', '3A · ALB Merge', false],
  8924: ['1A · control', '7D · anti-Ly6G', false],
  4902: ['6c · shATG9A', '6e · shNC', false],
  9191: ['6G · CRTC3KO', '7C · CTRL', false],
  8930: ['7B · Untranspl.', '9F · dAM day 30', false],
  9109: ['2A · Ctrl saline', '4D · cKO saline', false],
  8931: ['1B · Hylin a1', '5C · RGD-hylin', false],
  5051: ['4B · Ctrl d3', '4B · Micelles d5', false],
  6010: ['4B · EC109 Ctrl', '4E · KYSE150', true],
  9129: ['3E · HSPC SCM', '6K · BEL-A SCM', true],
  9108: ['1D · Aggrecan', '5A · ANGPTL4 HO', false],
  9210: ['4A · WT+WT 114 h', '4A · ΔparDE4', true],
  8941: ['6A · U251 Combo', '6A · U87 Combo', false],
  4769: ['2P · Control', '5N · AAV-miR152', false],
  9122: ['1F · Human β-cat.', '2B · Mouse TRAP', false],
  9143: ['2E · DMSO D24', '3D · WT D20', true],
  4743: ['2B · J20 18 mo', '2S2E · J20 12 mo', false],
  9128: ['2d · β-catenin', '5m · N-cadherin', false],
  9276: ['1N · Ctrl', '6F · CUMS+PIP2', false],
  9247: ['3B · WT-Shiverer', '9C · Control', false],
  9234: ['6C · AD CA1', '6I · AD DG', false],
  9199: ['5O · 17XNL', '10E · rab11a DN', false],
  9292: ['7C · left', '7C · right', false],
  9236: ['1H · MC16/+', '1I · MC16/+', false],
  9280: ['2a · CTRL', '8f · hBAG3-shRNA', false],
  4827: ['2H · CDC50A', '4F · Sir2A', false],
  8677: ['dLN (0.05)', 'iLN (0.06)', true],
  8726: ['b11L5F.1 71.3 °C', 'mFAP2 61.3 °C', false],
  8680: ['1B · TLR9-RAW', '2A · MEF lanes 1–3', false],
  8721: ['Exo-NF1 −DEAB', 'Exo-NF3 −DEAB', true],
  8702: ['UVRSV 7.4%', 'Placebo 6.5%', true],
  8684: ['1a · Control', '2a · Control', false],
  7556: ['S2d · si-NC', 'S5b · miR-198+PIK3R1', true],
  8681: ['4A · Control', '7C · ΔCRY (rot 90°)', false],
  8714: ['6c · POM-1 (6.0%)', '6c · CTLA-4/PD-1', true],
  8678: ['3c · shPDHA1-2', '5c · shRNA PDK1', true],
  8705: ['7a · eDREADD mPFC', '8a · ChR2 mPFC', true],
  8712: ['5a · +500 µM OA', '8a · Control ZIKV', false],
  7537: ['5c · Migration', '5c · Invasion', false],
  5179: ['8D · U251 (L2–4)', '8E · Patient (L4–6)', false],
  6567: ['4A · Fresh urine', '4A · Preserved', false],
  7220: ['4b · MKN74 TANs', '4b · TANs + IgG', false],
  7512: ['6B · ASC Control', '7B · LC3B Day 3', true],
  7514: ['3a · 231-C3, 3 h', '7a · 231-M1, 4 h', true],
  8679: ['4b · No inhibitor', '6b · + Antimycin A', true],
  4996: ['3b · Tscca Ctrl', '3c · Tca8113 siRNA', true],
  7222: ['3c · SW620 Ctrl', '5c · SW480 IMPDH2', true],
  7515: ['3a L · ExoCR4', '3a O · ExoCR4 + LY', true],
  7370: ['2C · MDA Nrf2', '2D · MDA shKeap1', true],
  8825: ['2H · CD38low', '2H · CD38high', true],
  5052: ['6A · miR-206 inh.', '7A · mimic NC', false],
  5175: ['5B · SGC-7901 mig.', '7A · BGC-823 inv.', false],
  6568: ['5a · Str 40 µg', '5a · FC 10 µg', true],
  7307: ['6b · D7 mouse 2', '6b · D7 mouse 4', true],
  7575: ['4A · Scramble', '4E · IGF1R + miR', false],
  7578: ['9c · Occludin Ctrl', '10 · NF-κB Ctrl', false],
  7580: ['4f · 786-O NC', '4f · OS-RC-2 DFP', false],
  7584: ['3H · shGli1', '6I · GANT-61', false],
  7524: ['4i · OE-MFN1', '4i · HepG2 sh-Ctrl', false],
  7214: ['2C · sh1, 24 h', '2C · shNC, 0 h', true],
  7368: ['4b · Day 40 left', '4b · Day 40 right', true],
  7215: ['4A · PANC-1 invasion', '6C · PANC-1 migration', false],
  6555: ['6E · HT-29, 3-MA', '6E · HCT116, 3-MA', true],
  7380: ['4B · Huh7 sh-FOXM1', '5C · HepG2 sh-KIF4A', false],
  7445: ['3 · EVLWI', '3 · SOFA', true],
  8713: ['5A · Control, Pre', '7A · Control Mφ, Pre', false],
  4767: ['4G · PROINS', '5D · MANF', false],
  4856: ['1c · P28 heart', '6e · P22 Ctrl', false],
  7364: ['4F · H1975', '4F · A549', false],
  7492: ['4C · Cont. shRNA', '4C · TG2 shRNA', false],
  7513: ['6a · Control 72h', '6a · DBAH 72h', false],
  7523: ['1a · 20 min', '1a · 34 min', true],
  7574: ['4i · Control', '4i · DTX', false],
  8742: ['ED8E · Ctrl', 'ED8E · CCR2 KO+CD115+', false],
  7652: ['MCF7', 'MDA-MB-231', false],
  7708: ['p-Akt (60 kDa)', 'p-mTOR (289 kDa)', true],
  6558: ['5d · CON Merged', '5d · UCP2 Merged', false],
  8740: ['1F · gld silica', '6C · wt saline', false],
  7223: ['4D · lenti miR-21', '6H · plasmid miR-21', false],
  8751: ['2E · sh-TDP43-1 Mig.', '7F · sh-TDP43-1 Inv.', true],
  8754: ['5A · Ctrl (PN d10)', '7A · Ctrl (PN d8)', false],
  7229: ['8b · G1 (24 h)', '9b · E2 (24 h)', false],
  7581: ['3E · SGC7901 Mig.', '3F · MKN45 Inv.', false],
  7381: ['5C · MCF-7/V + PD', '5E · BT-20 siRNA + PD', true],
  4829: ['4i · NT-TumorEXO', '5c · APC-IDEN', false],
  5194: ['7b · GBC-SD β-actin', '7b · NOZ β-actin', true],
  6556: ['7C · 1.4 MPa (41.4%)', '7C · +MB (17.9%)', true],
  7218: ['2C · Control (48 h)', '3B · Vector (48 h)', true],
  8765: ['4A · APAP+NAC', '4A · APAP+GSH', false],
  8805: ['1d · Human UVRAG', '2e · Mouse p62', false],
  8808: ['7D · Il4rα TKO', '8D · mTOR TKO', false],
  8841: ['1d · WT (day 15)', '6h · CCR2 (day 15)', true],
  6559: ['4d · 200 nM, 4 d', '4h · 200 nM, 6 d', true],
  4768: ['1B · Control, D1', '1B · Control, D6', true],
  8762: ['2E · si-MALAT1#1', '4F · Mimic', false],
  8706: ['2A · Boceprevir', '3A · Lopinavir', false],
  8851: ['ED5a · YZ9, D1–4', 'ED5a · PD, D3–4', true],
  7583: ['S7c · DDP, d15', 'S7c · DDP+CB, d20', false],
  4974: ['3B · GFP, 2 wk', '3B · mir-126, 2 wk', true],
  6566: ['7B · Control inset', '7B · 30 mg/kg inset', true],
  6570: ['1D · 1 mM Caf', '1D · 2 mM Caf', false],
  4861: ['4a · TSPOΔMG 14d', '8a · WT 14d', true],
  7213: ['6A · si-circ + STAT3', '6A · si-Ctrl + Vec', true],
  5176: ['2C · pSilencer/nc', '2C · wild type', false],
  7231: ['4A · MDA-MB-231', '9F · HUVEC+miR204', false],
  8850: ['1 · Syt2 C2AB', '2A · Syt1 CD WT', false],
  8764: ['6b · AGR-Scr', '7a · Nutlin-3', false],
  8768: ['1E · F0 Con', '3F · F1 Con', false],
  7225: ['5C · MCF-7/A ctrl', '5E · BT-20 ctrl', true],
  8804: ['1B · 8 wk Ctrl', '8B · OA + tub', false],
  8738: ['4a · EFO-21 Vec', '4b · SK-OV3 Vec', false],
  6565: ['3I · siFTO-IT1', '3I · +oeFTO+2DG', false],
  8806: ['1d · WT Hypoxia', '8c · WT Hypoxia', false],
  7579: ['6A · FC 4W', '6A · +AF-404 8W', true],
  7491: ['2A · HEp-2', '2B · SCC-15', false],
  7232: ['6C · Ad EV', '6C · Ad NAMPT', true],
  8970: ['ED 2f · Prefrontal', 'ED 9f · Brainstem', true],
  8766: ['1A · Control', '7F · Thy-1+AAV+LPS', false],
  8998: ['2C · D3 Anterior', '2C · D3 Middle', false],
  8873: ['S4 · H₂O₂ 25 µM', '5A · Ctrl Idh2+/+', false],
  7217: ['2c · SW480 par.', '7c · RACK1+3-MA', false],
  8878: ['2f · E17.5 cKO', '6e · Veh cKO', false],
  8767: ['3b · NCAPG2 Inv.', '4e · shSlug Mig.', false],
  6557: ['3B · Th1 (DMSO)', '3B · exTh17 (DMSO)', false],
  8872: ['4E · miR-24-2-5p', '7B · shKlf4 d5', false],
  8763: ['3E · High PRL-3', '5C · PTEN siRNA', false],
  7227: ['7B · PTBP1 siRNA', '7B · + CTTN-v1', false],
  8879: ['1C · E7.0 window', '7D · E11.5 plac.', false],
  8849: ['2E · Balb/c PBS', '6E · ST2−/− EAC', false],
  6569: ['5B · Niclosamide', '5B · ZSTK474', false],
  5054: ['4 · TUNEL 1:2', '4 · TUNEL 1:1', false],
  8989: ['2F · Gefitinib', '5F · Control', false],
  8987: ['2E · IgG + IMQ', '4B · +anti-IFNAR1', true],
  8971: ['5d · Skin E-KO', '7d · Tail E-KO', true],
  7536: ['6C · anti-miR-543', '6C · RAPA', true],
  7221: ['3A · DU145 Ctrl', '3A · DU145 NC', false],
  5053: ['4a · St Med', '4a · shHIF1α+NAC', false],
  5177: ['3E · Serum− 8.4%', '3E · +miR24 11.7%', true],
  8880: ['3d · dsNbSnRK2', '4d · +NbPP2C4', false],
  5116: ['1c · Ang II 48 h', '2c · Smyd3 OE', false],
  4781: ['1F · WT+Dox 0 h', '2E · +5Aza 0 h', false],
  4851: ['3d · murGB +MC', '5c · hepS +MC', false],
  5103: ['8 · PLA6 (0 s)', '8 · PLA4 (10 s)', false],
  7219: ['5B · Bel7402 inv.', '5B · HLF inv.', true],
  7535: ['1a · MGC-803 C', '1a · MGC-803 Ci', false],
  9016: ['6b · 40w aged', '7c · Young Veh', false],
  9017: ['2b · 7 DIV', '2-S1 · 21 DIV', true],
  9032: ['3C · Veh+Myelin', '4C · siAXL+PFF', true],
  9007: ['8I · Before transpl.', '3B · OiO', false],
  8891: ['6A · Scramble', '7B · Scramble', false],
  9014: ['1B · 0 h', '2I · Anti-23a', false],
  9015: ['7j · HFHC + XLIX', '2e · TM-shWDR6', false],
  8892: ['ED3e · Chow ctrl', '4k · MG control', false],
  9013: ['4f · dSLC2A5-C2', '5c · TJ46 200 mg', false],
  9006: ['3e · LKO+PPDPF', '6c · LKO+mut', false],
  8997: ['3G · SH-SY5Y NAD', '5B · HEK-293 NAD', false],
  4995: ['5e · CD86', '5e · CD40', true],
  9071: ['2A · vps23Δ', '5E · ART2 WT', false],
  9037: ['1a · CD34+ ATO', 'S1a · UT-7 IFN', false],
  8934: ['2I · MICU1ecKO', '8H · +AAV9-GFP', false],
  9035: ['2A · hNSC 40DAT', '5A · hNSC 15DAT', false],
  4952: ['8A · β3+/− + MV', '8G · Cilen. + MV', true],
  7228: ['5A · Non-tg Veh.', '5A · α-syn Veh.', false],
  7382: ['5A · Non-tg HE', '5A · α-syn HE', false],
  9057: ['1F · Ctrl (2D)', '4A · EHT1864 (2D)', true],
  9030: ['3A · Mig. si+PEG10', '6C · Inv. +miR27a', false],
  9082: ['3g · GS5 sgZNF117', '4f · PS30 sgGFP', false],
  9058: ['2C · Unstable', '6C · Stable s/st', false],
  8933: ['2G · Ad5-Control', '3G · AAV8-Control', false],
  4862: ['2a · Kras/p53 Ldha', '5a · DMBA/TPA Ldha', false],
  4782: ['5a · Human p-ERK', '6d · Mouse β-cat.', false],
  9040: ['8H · 3044 Chol.', '8S2A · 5788 Untr.', false],
  9004: ['2H · TAC+Veh', '6K · WT, TAC+Sim', false],
  8919: ['2A · siCon RAP80', '5A · siCon RAP80', false],
  8918: ['6A · CD68 merge', '7A · CD83 merge', true],
  8889: ['2a · NDC nitrotyr.', '5a · NDC F4/80', false],
  8707: ['6C · non-ischemic', '9C · ischemic', false],
  5048: ['6C · Los', '6C · Ang (1–7)', true],
  9080: ['1E · PA+MG132', '4D · MG132 −ASK1i', false],
  9075: ['6D · WT 120s UV-C', '8A · WT 120s UV-A', true],
  9074: ['1h · si-HMGB2 48h', '6g · +OE-C/EBPβ', false],
  9072: ['6C · GSC3028', '8C · GSC23 DMSO', true],
  9106: ['2a · BRCA2-EdU', '3a · RAD51-EdU', true],
  9094: ['1C · 0 µg/mL', '4D · 0 µg/mL', false],
  9091: ['4F · 25 µg pH7.4', '6E · 12.5 µg pH5', false],
  9078: ['6B · Sh-scr BMP2', '7A · BMP5+DPBS', false],
  9056: ['4c · U2OS Neg.', '5c · U2OS Ctrl', false],
  7226: ['7D · HCT116', '7D · +MSC(siTRPC3)', false],
  9085: ['5B · Pt #1 Relapse', '8B · Surgical DR4', false],
  9083: ['1A · Case 4 Tumor', '4B · Case 6', false],
  4836: ['3C · WT (3–4)', '5C · CondKO (2–3)', false],
  9119: ['3F · TEM cell 1', '3F · TEM cell 2', false],
  8932: ['5F · Col-0 100 nM', '7H · Col-0 +75 nM', true],
  9089: ['2 · Hyp.+Bai. 40X', '4 · Normoxia 600X', false],
  9079: ['3B · ChR2 (itch)', '4B · hM4Di (pain)', true],
  9099: ['1h · Sham ADAM10', '5a · Sham CX3CL1', false],
  9090: ['4C · Pex3−/−', '8B · Pex3/P16+/−', false],
  4994: ['6a · WT sham', '6a · Mdk−/− sham', false],
  8910: ['2A · KO Ki67', '4A · WT STAT5', false],
  4942: ['1C · hilar B6', '4F · B220 1 h', false],
  8925: ['1B · invasion', '4D · migration', true],
  8943: ['1d · Saline', '7c · Ly6C+ KO', false],
  8911: ['3B · siPPARγ', '4B · NC', false],
  9211: ['3l · blanket UV', '4b · masked UV', false],
  5055: ['6a · SGC LV-HIF1α', '6a · BGC LV-ctrl', true],
  4859: ['1A · E. coli cult.', '2I · 5% bleach', false],
  4722: ['1f′ · P150 adenoma', '4b · P170 adenoma', false],
  9223: ['1C″ · Fmi control', '2J · Stbm control', false],
  9092: ['4De · Lepr-KO Veh', '4Dg · ZDF Veh', false],
  8940: ['1I · Unmot. (n=9)', '4J · Unmot. (n=7)', false],
  8935: ['1e · Hypoxia HT29', '3e · shGDF15 NC', true],
  9179: ['2a · Lung 1.0mg/kg', '4a · Lung 0.5mg/kg', false],
  6561: ['Blank Hoechst', 'SK-OV-3 Merge', true],
  5104: ['NE spleen', 'NE-liposome', false],
  4951: ['2l · n-octane', '4c · Pd-enzyme', false],
  8944: ['2F · +gefitinib', '3C · shGLI1', false],
  5196: ['2F · 5-aza-dC', '3H · Control', false],
  9198: ['2C · Trpm7 fl/fl', '5D · M7-Em KO', false],
  9127: ['3e · Δcf1/SAS6L', 'ED4g · Δcf5/CF1', false],
  9110: ['1E · shOptn', '7A · shOptn+BSA', false],
  9093: ['2d · CCl4 IL-24 KO', '4c · CCl4 WT', false],
  8942: ['3E · shFBP1 DAPI', '5G · Control DAPI', false],
  8939: ['5E · Vehicle', '6D · Anti-VEGF', false],
  8937: ['2D · Human GLI1', '5A · Mouse xenog.', false],
  4718: ['3-S1 · WT sperm', '4C · WT spermatid', false],
  9193: ['1I · Baboon', '1L · Bonobo', true],
  8978: ['4A · PFC ASC', '5A · PFC P20', true],
  8968: ['1I · Sens. H&E', '5G · Resist. H&E', false],
  9124: ['1O · Cis (200 μm)', '7I · Cis+ (100 μm)', false],
  9112: ['3M · WT control', '5S1C · TxGakaMet', true],
  8977: ['2H · 28d Control', '6C1 · MI+shHMGB1', true],
  9293: ['6F · srGAP2 S206A', '10C · +SDC4 KD', false],
  9209: ['7B · NTC control', '8B · CPD22 100 nM', false],
  9197: ['2c · siCtrl (24h)', '6a · GFP (24h)', false],
  9176: ['1A · WT E14.5', '6I · Gpat4/Sting', false],
  8966: ['1f · HD (Merged)', '3e · HD-NAC', false],
  5113: ['Post N', 'D14', true],
  4860: ['1I · CORT', '7J · CORT+Cur', false],
  9294: ['2D · Veh', '6B · Ctrl', false],
  9174: ['1a · AD2', '4a · AD2+SGK1', false],
  8967: ['4A · FGF10+UVB+', '5A · UVB−FGF10+', false],
  5178: ['N1ICD+shYAP1', 'YAP1+shNotch1', false],
  4927: ['4E · Control', '4E · siThsd4', true],
  9182: ['4-S1 · serpinf1', '4-S3 · serpinf1', false],
  9151: ['4C · siNC', '6A · siTRIM59+A1', true],
  9144: ['2e · Control', '7a · Suramin', false],
  9125: ['1E · 5188 inh+mim', '6C · SP1', true],
  9175: ['5C · EPOR Merge', '2I · GSDMD-N', true],
  7777: ['2E · SiHa E-cad.', '2E · HeLa Vim.', false],
  9222: ['2C · PCNA Merge', '3C · MASH1 Merge', false],
  9145: ['1 · Untransfected', '4A · 48h LV16-NC', true],
  9146: ['1A · I/R TEM', '5E · I/R + ago-NC', false],
  5063: ['3D · MGC803 Mig.', '3D · MGC803 Inv.', true],
  4969: ['2d · 0.1 C (1.7V)', '3e · 409 s tip', false],
  9200: ['3c · Six2-iC9+/+', '6c · wild-type', false],
  9181: ['Fig. 6 · Colon', 'Fig. 7 · Lung', true],
  9253: ['2E · Flox/Flox', '6I · shFoxO3a', false],
  9244: ['3C · +Hg WT', '5A · −L-Pro WT', false],
  9201: ['3B · 72 h OsmG', '4D · D30 OsmG', true],
  9126: ['5c · M-CSF FLL', '6c · TGF-β1 FLL', false],
  9254: ['2D · MDS-EB1', '4-S2B · AML5', false],
  9275: ['1h · CBPWT H&E', '5g · CBPWT p53f/f', true],
  9256: ['4E · TrpA1/+ 5d', '4E · 23E10>TrpA1', false],
  9246: ['5S3C · adgf⁻+Ino', '10S1A · carB⁻+ADA', false],
  9304: ['4E · WT adult', '6G · WT-P14', false],
  9281: ['2i · DKO 1 wpt', '6h · DKO 5 dpt', false],
  6564: ['3A · 0.5 mM TCPP', '3A · 0.025mM TNPP', false],
  4858: ['2b · agomiR+CME', '3b · antag.+CME', false],
  8890: ['3k · WT 3 mo', '4g · NP-159 4 mo', true],
  5259: ['4C · A549 mim-NC', '4C · H1299 Anti-NC', false],
  9245: ['6e · cGAL53', '7e · Control', false],
  9282: ['2E · NEAT1', '4E · SatIII', false],
  9255: ['3e · rLLB', '7a · rLLB+GDC', false],
  9235: ['1D · C1 D50', '3C · C1 D50', false],
  9178: ['1-S4 · WT crush', '4-S2 · WT crush', true],
  9177: ['4A · WT gel', 'S2 · ED* gel', true],
  4930: ['3E · WT 16 kHz', '3E · +/ΔE4 8 kHz', false],
  9305: ['2G · envelope', '2H · membrane', false],
  9289: ['3C · 2H (left)', '3F · 2H (right)', false],
  // PMC5472494, Oncogene 2017, Fig. 3c Ctr and Fig. 8c Ctr (GRM3 IHC). Both are
  // native crops of the PDF-embedded rasters. The Fig. 3c panel lines up with the right strip of Fig. 8c.
  9120: ['3c · Ctr', '8c · Ctr', true],
}

function ease(p: number, a: number, b: number) {
  const t = Math.max(0, Math.min(1, (p - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

export type TransformStepKind = 'original' | 'flip' | 'rotate' | 'scale' | 'align' | 'compare'
export interface TransformStep {
  kind: TransformStepKind
  label: string
  detail: string
}
export interface AlignDecomposition {
  flip: boolean
  rotation: number
  angleDeg: number
  sx: number
  sy: number
  scale: number
  tx: number
  ty: number
  overlapPct: number
  overlapBox: { x: number; y: number; w: number; h: number }
  focusBox: { x: number; y: number; w: number; h: number }
  steps: TransformStep[]
}

function fmtSigned(n: number): string {
  const r = Math.round(n)
  return r > 0 ? '+' + r : r < 0 ? '−' + Math.abs(r) : '0'
}

function fmtAngleLabel(deg: number): string {
  const abs = Math.abs(deg)
  if (Math.abs(abs - 180) <= 1.5) return '180°'
  if (Math.abs(abs - 90) <= 1.5) return (deg > 0 ? '+90°' : '−90°')
  const r = Math.round(deg)
  return (r > 0 ? '+' + r : r < 0 ? '−' + Math.abs(r) : '0') + '°'
}

function fmtScaleLabel(sx: number, sy: number): string {
  if (Math.abs(sx - sy) > 0.04) return `${sx.toFixed(2)}×/${sy.toFixed(2)}×`
  return `${((sx + sy) / 2).toFixed(2)}×`
}

/** Decompose an ImageCompareAlign into ordered human-readable transform steps and smart overlap framing. */
export function decomposeAlign(align: ImageCompareAlign): AlignDecomposition {
  const [a, b, c, d, tx, ty] = align.matrix
  const det = a * d - b * c
  const flip = det < 0
  // Factor out local horizontal mirror (diag(-1, 1)) before extracting rotation & scale.
  const a1 = flip ? -a : a
  const b1 = flip ? -b : b
  const rotation = Math.atan2(b1, a1)
  let angleDeg = (rotation * 180) / Math.PI
  if (angleDeg <= -180) angleDeg += 360
  if (angleDeg > 180) angleDeg -= 360
  const sx = Math.hypot(a1, b1)
  const sy = Math.hypot(c, d)
  const scale = (sx + sy) / 2

  const corners: [number, number][] = [
    [0, 0], [align.b_w, 0], [0, align.b_h], [align.b_w, align.b_h],
  ]
  const inA = corners.map(([x, y]) => [a * x + c * y + tx, b * x + d * y + ty] as [number, number])
  const xs = inA.map(pt => pt[0])
  const ys = inA.map(pt => pt[1])
  const ox0 = Math.max(0, Math.min(...xs))
  const ox1 = Math.min(align.a_w, Math.max(...xs))
  const oy0 = Math.max(0, Math.min(...ys))
  const oy1 = Math.min(align.a_h, Math.max(...ys))
  const ow = Math.max(0, ox1 - ox0)
  const oh = Math.max(0, oy1 - oy0)
  const overlapBox = { x: ox0, y: oy0, w: ow, h: oh }
  const overlapPct = (align.a_w > 0 && align.a_h > 0) ? (ow * oh) / (align.a_w * align.a_h) : 0

  // Zoom into the shared overlap (with ~22% margin) when overlap is a smaller slice of Panel A.
  let focusBox = { x: 0, y: 0, w: align.a_w, h: align.a_h }
  if (overlapPct > 0.02 && overlapPct < 0.65 && ow >= 16 && oh >= 16) {
    const padX = Math.max(ow * 0.22, align.a_w * 0.06)
    const padY = Math.max(oh * 0.22, align.a_h * 0.06)
    const fx0 = Math.max(0, ox0 - padX)
    const fy0 = Math.max(0, oy0 - padY)
    const fx1 = Math.min(align.a_w, ox1 + padX)
    const fy1 = Math.min(align.a_h, oy1 + padY)
    if (fx1 - fx0 >= 20 && fy1 - fy0 >= 20) {
      focusBox = { x: fx0, y: fy0, w: fx1 - fx0, h: fy1 - fy0 }
    }
  }

  const steps: TransformStep[] = [
    { kind: 'original', label: 'Original', detail: 'Original unaltered panels' },
  ]
  if (flip) {
    steps.push({ kind: 'flip', label: 'Mirror', detail: 'Mirror panel B horizontally' })
  }
  if (Math.abs(angleDeg) > 2) {
    const ang = fmtAngleLabel(angleDeg)
    steps.push({ kind: 'rotate', label: 'Rotate ' + ang, detail: 'Rotate panel B ' + ang })
  }
  if (Math.abs(sx - 1) > 0.03 || Math.abs(sy - 1) > 0.03) {
    const sc = fmtScaleLabel(sx, sy)
    steps.push({ kind: 'scale', label: 'Scale ' + sc, detail: 'Resize panel B (' + sc + ')' })
  }
  const hasShift = Math.abs(tx) > 3 || Math.abs(ty) > 3
  steps.push({
    kind: 'align',
    label: 'Align',
    detail: hasShift ? `Shift (${fmtSigned(tx)}, ${fmtSigned(ty)} px) to overlap` : 'Align panel B onto panel A',
  })
  steps.push({
    kind: 'compare',
    label: 'Compare',
    detail: overlapPct < 0.65
      ? `Compare shared overlap (${Math.round(overlapPct * 100)}%)`
      : 'Compare aligned overlap',
  })

  return { flip, rotation, angleDeg, sx, sy, scale, tx, ty, overlapPct, overlapBox, focusBox, steps }
}

function stepProgressFor(steps: TransformStep[], kind: TransformStepKind, pos: number): number {
  const idx = steps.findIndex(s => s.kind === kind)
  if (idx < 0) return 0
  return ease(pos, idx - 1, idx)
}

function AlignedCrops({
  pair, onError, labelA, labelB, uid, progress,
  interactive, stepIndex = 0, compareSplit = 0.5, compareMode = 'split',
}: {
  pair: ImageCompareData
  onError: () => void
  labelA: string
  labelB: string
  uid: string
  progress: number
  interactive?: boolean
  stepIndex?: number
  compareSplit?: number
  compareMode?: 'fade' | 'split'
}) {
  const align = pair.align!
  const dec = decomposeAlign(align)
  const [ma, mb, mc, md, mx, my] = align.matrix
  const { steps, focusBox, overlapBox } = dec
  const lastStep = steps.length - 1

  // Map either continuous interactive stepIndex (0..lastStep) or pure animation progress (0..1)
  // onto step position pos in [0, lastStep] plus a curtain-sweep value during Compare.
  let pos: number
  let wipe = compareSplit
  if (interactive) {
    pos = Math.max(0, Math.min(lastStep, stepIndex))
  } else {
    // Video/auto-progress mode: spend first 72% stepping through each transform one by one,
    // then 28% sweeping the split-curtain across the aligned overlap.
    const compareStart = 0.72
    if (progress <= compareStart) {
      pos = (progress / compareStart) * lastStep
      wipe = 0.5
    } else {
      pos = lastStep
      const t = (progress - compareStart) / (1 - compareStart)
      // Sweep 0.15 -> 0.85 -> 0.50 so both sides of every structure are clearly revealed.
      wipe = t < 0.5 ? 0.15 + 0.70 * ease(t, 0, 0.5) : 0.85 - 0.35 * ease(t, 0.5, 1)
    }
  }

  const flipT = stepProgressFor(steps, 'flip', pos)
  const rotT = stepProgressFor(steps, 'rotate', pos)
  const scaleT = stepProgressFor(steps, 'scale', pos)
  const alignT = stepProgressFor(steps, 'align', pos)
  const compareT = stepProgressFor(steps, 'compare', pos)

  const activeIdx = Math.min(lastStep, Math.max(0, Math.round(pos)))
  const activeStep = steps[activeIdx]

  // Side-by-side slot geometry: Panel A steady on left, Panel B transforms step-by-step on right.
  const slotW = 158
  const slotH = 166
  const slotY = 34
  const aSlotX = 14
  const bSlotX = 188

  // Compute fitted image rect inside each slot so transforms pivot cleanly around B's visual center.
  const fitRect = (w: number, h: number, sx0: number, sy0: number, sw: number, sh: number) => {
    const r = Math.min(sw / Math.max(1, w), sh / Math.max(1, h))
    const rw = w * r
    const rh = h * r
    return { x: sx0 + (sw - rw) / 2, y: sy0 + (sh - rh) / 2, w: rw, h: rh, r }
  }
  const rectA = fitRect(align.a_w, align.a_h, aSlotX, slotY, slotW, slotH)
  const rectB = fitRect(align.b_w, align.b_h, bSlotX, slotY, slotW, slotH)
  const bCx = rectB.x + rectB.w / 2
  const bCy = rectB.y + rectB.h / 2

  // During Rotate/Scale in the right slot, keep B bounded inside the slot while clearly showing
  // the relative magnification change vs Panel A.
  const targetSx = Math.max(0.55, Math.min(1.45, dec.sx))
  const targetSy = Math.max(0.55, Math.min(1.45, dec.sy))
  const curAngle = dec.angleDeg * rotT
  const rad = (curAngle * Math.PI) / 180
  const curSx = 1 + (targetSx - 1) * scaleT
  const curSy = 1 + (targetSy - 1) * scaleT
  const rotBoundW = Math.abs(rectB.w * curSx * Math.cos(rad)) + Math.abs(rectB.h * curSy * Math.sin(rad))
  const rotBoundH = Math.abs(rectB.w * curSx * Math.sin(rad)) + Math.abs(rectB.h * curSy * Math.cos(rad))
  const fitGuard = Math.min(1, slotW / Math.max(1, rotBoundW), slotH / Math.max(1, rotBoundH))
  const flipScaleX = 1 - 2 * flipT
  const bTransform = `translate(${bCx.toFixed(2)} ${bCy.toFixed(2)}) rotate(${curAngle.toFixed(2)}) scale(${(curSx * fitGuard * flipScaleX).toFixed(4)} ${(curSy * fitGuard).toFixed(4)}) translate(${(-bCx).toFixed(2)} ${(-bCy).toFixed(2)})`

  // Transition cleanly from Side-by-Side into Aligned Viewport during the Align step.
  const sbsOpacity = 1 - alignT
  const ovOpacity = alignT

  // Inside the aligned viewport (in Panel A native coordinates):
  // During Align (compareT == 0), gently slide B in over the last ~15% of its shift so registration is tangible.
  const slideRem = (1 - alignT) * 0.25
  const slideDx = -mx * slideRem
  const slideDy = -my * slideRem
  const bAlignedMatrix = `matrix(${ma} ${mb} ${mc} ${md} ${(mx + slideDx).toFixed(3)} ${(my + slideDy).toFixed(3)})`

  // Map split curtain across the actual overlap span (clamped to focusBox) so every pixel of slider travel compares real shared features.
  const spanX0 = overlapBox.w >= 10 ? Math.max(focusBox.x, overlapBox.x) : focusBox.x
  const spanX1 = overlapBox.w >= 10 ? Math.min(focusBox.x + focusBox.w, overlapBox.x + overlapBox.w) : focusBox.x + focusBox.w
  const splitX = spanX0 + Math.max(0, Math.min(1, wipe)) * Math.max(1, spanX1 - spanX0)

  const isSplitCompare = compareT > 0.05 && compareMode === 'split'
  const bOverlayOpacity = compareT > 0.05
    ? (compareMode === 'fade' ? Math.max(0, Math.min(1, wipe)) : 1)
    : 0.72 * alignT

  // Compute outer SVG x-coordinate of the split curtain divider for a crisp uniform-width hairline.
  const vpX = 18
  const vpY = 34
  const vpW = 324
  const vpH = 166
  const vpScale = Math.min(vpW / Math.max(1, focusBox.w), vpH / Math.max(1, focusBox.h))
  const vpDrawW = focusBox.w * vpScale
  const vpDrawH = focusBox.h * vpScale
  const vpOffX = vpX + (vpW - vpDrawW) / 2
  const vpOffY = vpY + (vpH - vpDrawH) / 2
  const dividerOuterX = vpOffX + (splitX - focusBox.x) * vpScale

  const safeId = uid.replace(/[^a-zA-Z0-9_-]/g, '')
  const frameClipId = `${safeId}-frame`
  const splitClipId = `${safeId}-split`
  const slotBClipId = `${safeId}-slotb`

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={`${labelA} and ${labelB}. ${activeStep.detail}.`}
      fontFamily="DM Sans, sans-serif" fill="#21172a" fontSize="13.5" fontWeight="600">
      <defs>
        <clipPath id={slotBClipId}>
          <rect x={bSlotX} y={slotY} width={slotW} height={slotH} rx="2" />
        </clipPath>
      </defs>

      {/* Top panel labels */}
      {sbsOpacity > 0.02 && (
        <g opacity={sbsOpacity}>
          <text x={aSlotX + slotW / 2} y="23" textAnchor="middle">{labelA}</text>
          <text x={bSlotX + slotW / 2} y="23" textAnchor="middle"
            fill={activeIdx > 0 && activeStep.kind !== 'original' ? '#007267' : '#21172a'}>
            {labelB}
          </text>
        </g>
      )}
      {ovOpacity > 0.02 && (
        <g opacity={ovOpacity} fontSize="13">
          <text x={vpX} y="23" fill="#21172a">{labelA}</text>
          <text x={vpX + vpW} y="23" textAnchor="end" fill="#007267">{labelB}</text>
        </g>
      )}

      {/* Phase 1: Side-by-side with sequential individual transforms applied to Panel B */}
      {sbsOpacity > 0.01 && (
        <g opacity={sbsOpacity}>
          <rect x={aSlotX} y={slotY} width={slotW} height={slotH} fill="#f4efe4" rx="2" />
          <rect x={bSlotX} y={slotY} width={slotW} height={slotH} fill="#f4efe4" rx="2" />
          <image href={pair.panel_a_url}
            x={rectA.x} y={rectA.y} width={rectA.w} height={rectA.h}
            preserveAspectRatio="none" onError={onError} />
          <g clipPath={`url(#${slotBClipId})`}>
            <image href={pair.panel_b_url}
              x={rectB.x} y={rectB.y} width={rectB.w} height={rectB.h}
              transform={bTransform}
              preserveAspectRatio="none" onError={onError} />
          </g>
        </g>
      )}

      {/* Phase 2 & 3: Exact affine-aligned viewport (smart-cropped around shared overlap) */}
      {ovOpacity > 0.01 && (
        <g opacity={ovOpacity}>
          <rect x={vpOffX} y={vpOffY} width={vpDrawW} height={vpDrawH} fill="#141316" rx="2" />
          <svg x={vpOffX} y={vpOffY} width={vpDrawW} height={vpDrawH}
            viewBox={`${focusBox.x} ${focusBox.y} ${focusBox.w} ${focusBox.h}`}
            preserveAspectRatio="none">
            <defs>
              <clipPath id={frameClipId}>
                <rect x={focusBox.x} y={focusBox.y} width={focusBox.w} height={focusBox.h} />
              </clipPath>
              <clipPath id={splitClipId}>
                <rect x={splitX} y={focusBox.y}
                  width={Math.max(0, focusBox.x + focusBox.w - splitX)}
                  height={focusBox.h} />
              </clipPath>
            </defs>
            <g clipPath={`url(#${frameClipId})`}>
              <image href={pair.panel_a_url} x={0} y={0} width={align.a_w} height={align.a_h}
                preserveAspectRatio="none" onError={onError} />
              {bOverlayOpacity > 0.01 && (
                <g clipPath={isSplitCompare ? `url(#${splitClipId})` : undefined} opacity={bOverlayOpacity}>
                  <image href={pair.panel_b_url} x={0} y={0} width={align.b_w} height={align.b_h}
                    transform={bAlignedMatrix} preserveAspectRatio="none" />
                </g>
              )}
            </g>
          </svg>
          {isSplitCompare && (
            <g pointerEvents="none">
              <line x1={dividerOuterX} y1={vpOffY} x2={dividerOuterX} y2={vpOffY + vpDrawH}
                stroke="#fffcf4" strokeWidth="2.4" opacity="0.92" />
              <line x1={dividerOuterX} y1={vpOffY} x2={dividerOuterX} y2={vpOffY + vpDrawH}
                stroke="#007267" strokeWidth="1" />
            </g>
          )}
        </g>
      )}

      {/* Crisp bottom step caption */}
      <path d="M14 210H346" stroke="#dfd8cd" />
      <text x="14" y="228" fontSize="12" fontWeight="600"
        fill={activeStep.kind === 'compare' || activeStep.kind === 'align' ? '#007267' : '#716878'}>
        {`${activeIdx + 1}/${steps.length} · ${activeStep.detail}`}
      </text>
    </svg>
  )
}

// Catalogued findings use the labels above. Findings loaded from the database
// pass labelA, labelB and alignedFade instead, so no catalog entry is needed.
export function PairedCrops({ id, progress, pair, onError, labelA, labelB, alignedFade,
  interactive, stepIndex, compareSplit, compareMode }: {
  id: number
  progress: number
  pair: ImageCompareData
  onError: () => void
  labelA?: string
  labelB?: string
  alignedFade?: boolean
  interactive?: boolean
  stepIndex?: number
  compareSplit?: number
  compareMode?: 'fade' | 'split'
}) {
  const uid = useId()
  const catalogued = pairs[id]
  const [a, b, aligned] = catalogued ?? [labelA ?? pair.panel_a_label, labelB ?? pair.panel_b_label, alignedFade ?? false]

  if (pair.align !== undefined) {
    return <AlignedCrops
      pair={pair} onError={onError} labelA={a} labelB={b} uid={uid}
      progress={progress} interactive={interactive}
      stepIndex={stepIndex} compareSplit={compareSplit} compareMode={compareMode}
    />
  }

  // Legacy path — keep exactly as-is for backward compatibility with tests
  const join = ease(progress, 0.1, 0.3) - ease(progress, 0.75, 0.94)
  const reveal = ease(progress, 0.38, 0.66)
  const emphasis = join * (1 - 2 * reveal)
  const split = aligned ? 0 : 52 * emphasis

  return (
    <svg viewBox="0 0 360 240" width="100%" display="block" role="img"
      aria-label={(labelA ?? pair.panel_a_label) + ' and ' + (labelB ?? pair.panel_b_label)}
      fontFamily="DM Sans, sans-serif" fill="#21172a" fontSize="14" fontWeight="600">
      {[a, b].map((label, i) => {
        const overlay = aligned ? join : 0
        const width = 160 + 164 * overlay + (i ? -split : split)
        const x = 14 + (i ? 172 * (1 - overlay) + split : 0) + 4 * overlay
        const focus = i ? -emphasis : emphasis
        return (
          <g key={label}>
            <text x={i ? 266 : 94} y="25" textAnchor="middle" fill={focus > 0.45 ? '#b13216' : '#21172a'}>{label}</text>
            <image href={i ? pair.panel_b_url : pair.panel_a_url}
              x={x} y="40" width={width} height="186" preserveAspectRatio="xMidYMid meet"
              opacity={aligned && i ? 1 - join * (1 - reveal) : 1}
              onError={onError} />
          </g>
        )
      })}
    </svg>
  )
}
