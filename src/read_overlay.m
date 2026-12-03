#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 2) return 1;
        NSURL *directory = [NSURL fileURLWithPath:@(argv[1]) isDirectory:YES];
        NSArray<NSURL *> *files = [[NSFileManager defaultManager] contentsOfDirectoryAtURL:directory
                                                          includingPropertiesForKeys:nil options:0 error:NULL];
        NSMutableDictionary *results = [NSMutableDictionary dictionary];
        NSError *recognitionError = nil;
        for (NSURL *file in files) {
            @autoreleasepool {
                if (![file.pathExtension isEqualToString:@"jpg"]) continue;
                VNRecognizeTextRequest *request = [VNRecognizeTextRequest new];
                request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
                request.usesLanguageCorrection = NO;
                request.recognitionLanguages = @[@"en-US"];
                VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:file options:@{}];
                NSError *error = nil;
                if (![handler performRequests:@[request] error:&error]) {
                    recognitionError = error;
                    continue;
                }
                NSMutableArray<NSString *> *lines = [NSMutableArray array];
                for (VNRecognizedTextObservation *observation in request.results) {
                    NSString *line = [observation topCandidates:1].firstObject.string;
                    if (line != nil) [lines addObject:line];
                }
                results[file.URLByDeletingPathExtension.lastPathComponent] = [lines componentsJoinedByString:@"\n"];
            }
        }
        if (results.count == 0 && recognitionError != nil) {
            fprintf(stderr, "%s\n", recognitionError.localizedDescription.UTF8String);
            return 1;
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:results options:0 error:NULL];
        if (json == nil) return 1;
        fwrite(json.bytes, 1, json.length, stdout);
    }
    return 0;
}
